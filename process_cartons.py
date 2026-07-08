import os
import argparse
import cv2
import numpy as np
import yaml
import open3d as o3d
from ultralytics import FastSAM, YOLO

def load_data(dataset_dir, sample_id):
    print(f"Loading data for sample: {sample_id}")
    color_path = os.path.join(dataset_dir, "color", f"{sample_id}.png")
    depth_path = os.path.join(dataset_dir, "depth", f"{sample_id}.png")
    camera_info_path = os.path.join(dataset_dir, "camera_info", f"{sample_id}.yaml")
    
    color_img = cv2.imread(color_path)
    depth_img = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    
    with open(camera_info_path, 'r') as f:
        cam_info = yaml.safe_load(f)
        
    return color_img, depth_img, cam_info

def get_intrinsics(cam_info):
    depth_K = cam_info['depth']['K']
    fx = depth_K[0]
    fy = depth_K[4]
    cx = depth_K[2]
    cy = depth_K[5]
    return fx, fy, cx, cy

def depth_to_3d(u, v, z, fx, fy, cx, cy):
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    return x, y, z

def estimate_pose(points_3d):
    centroid = np.mean(points_3d, axis=0)
    
    # PCA on X-Y plane for yaw orientation
    xy_points = points_3d[:, :2]
    # Center the points
    xy_centered = xy_points - np.mean(xy_points, axis=0)
    
    # Calculate covariance matrix
    cov_matrix = np.cov(xy_centered, rowvar=False)
    
    # Eigen decomposition
    try:
        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
        # Principal axis is the eigenvector with the largest eigenvalue
        principal_axis = eigenvectors[:, 1]
        yaw = np.arctan2(principal_axis[1], principal_axis[0])
    except np.linalg.LinAlgError:
        yaw = 0.0
        
    return centroid, yaw

def main():
    parser = argparse.ArgumentParser(description="Carton Box 3D Instance Segmentation")
    parser.add_argument("--dataset", type=str, default="/home/anirudh/percipio_captures", help="Path to dataset directory")
    parser.add_argument("--sample", type=str, default="0000_1783175474_655846000", help="Sample ID to process")
    parser.add_argument("--model", type=str, default="FastSAM-s.pt", help="Segmentation model to evaluate (e.g. yolov8n-seg.pt, FastSAM-s.pt)")
    args = parser.parse_args()

    # 1. Load Data
    color_img, depth_img, cam_info = load_data(args.dataset, args.sample)
    fx, fy, cx, cy = get_intrinsics(cam_info)
    
    # Resize color to match depth resolution (1280x960)
    h_d, w_d = depth_img.shape
    color_img_resized = cv2.resize(color_img, (w_d, h_d), interpolation=cv2.INTER_LINEAR)
    
    # --- 3D WORKSPACE PRE-COMPUTATION (RANSAC Table Plane) ---
    print("Computing 3D table plane via RANSAC...")
    # Convert depth image to 3D for plane detection (downsampled)
    z_all = depth_img / 1000.0
    valid = z_all > 0
    y_all, x_all = np.where(valid)
    z_all = z_all[valid]
    x_all_3d, y_all_3d, z_all_3d = depth_to_3d(x_all, y_all, z_all, fx, fy, cx, cy)
    
    full_pcd = o3d.geometry.PointCloud()
    full_pcd.points = o3d.utility.Vector3dVector(np.column_stack((x_all_3d, y_all_3d, z_all_3d)))
    full_pcd = full_pcd.voxel_down_sample(voxel_size=0.03) # Downsample for speed
    
    # RANSAC plane fitting
    plane_model, inliers = full_pcd.segment_plane(distance_threshold=0.02, ransac_n=3, num_iterations=1000)
    [A, B, C, D] = plane_model
    plane_norm = np.sqrt(A**2 + B**2 + C**2)
    print(f"Table Plane detected: {A:.3f}x + {B:.3f}y + {C:.3f}z + {D:.3f} = 0")
    
    # 2. 2D Instance Segmentation
    print(f"Running {args.model} for instance segmentation...")
    if 'FastSAM' in args.model:
        model = FastSAM(args.model)
        results = model(color_img_resized, device='cpu', conf=0.4, iou=0.9)
    else:
        model = YOLO(args.model)
        results = model(color_img_resized, device='cpu')
    
    if results[0].masks is None:
        print("No objects detected!")
        return
        
    masks = results[0].masks.data.cpu().numpy()
    print(f"Detected {len(masks)} raw masks.")
    
    # 3. 3D Masking & Projection
    cartons = []
    
    for i, mask in enumerate(masks):
        # Resize mask if it doesn't match image (Ultralytics sometimes returns downscaled masks)
        if mask.shape != (h_d, w_d):
            mask = cv2.resize(mask, (w_d, h_d), interpolation=cv2.INTER_NEAREST)
            
        mask = mask.astype(bool)
        area = np.sum(mask)
        
        # Filter out noise or background (e.g., < 5000 pixels or > 60% of image)
        if area < 10000 or area > (h_d * w_d * 0.6):
            continue
            
        # Geometric Solidity Check (Boxes are convex)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) > 0:
            cnt = max(contours, key=cv2.contourArea)
            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            if hull_area > 0:
                solidity = float(area) / hull_area
                if solidity < 0.70: # Irregular shape, likely not a box
                    continue
        else:
            continue
            
        z_values = depth_img[mask]
        
        # Filter invalid depth (0)
        valid_depth = z_values > 0
        z_values = z_values[valid_depth] / 1000.0 # Convert mm to meters
        
        if len(z_values) < 1000:
            continue
            
        y_indices, x_indices = np.where(mask)
        x_indices = x_indices[valid_depth]
        y_indices = y_indices[valid_depth]
        
        # Project 2D to 3D
        x, y, z = depth_to_3d(x_indices, y_indices, z_values, fx, fy, cx, cy)
        
        # Filter out points that belong to the table plane
        distances = np.abs(A*x + B*y + C*z + D) / plane_norm
        off_table_mask = distances > 0.05 # 5cm above the table
        
        x = x[off_table_mask]
        y = y[off_table_mask]
        z = z[off_table_mask]
        
        if len(z) < 500: # Mostly table points
            continue
            
        points_3d = np.column_stack((x, y, z))
        
        # Filter outliers statistically
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points_3d)
        pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        filtered_points = np.asarray(pcd.points)
        
        if len(filtered_points) < 500:
            continue
            
        # 4. Pose Estimation
        centroid, yaw = estimate_pose(filtered_points)
        
        cartons.append({
            'id': i,
            'centroid': centroid,
            'yaw': yaw,
            'points': filtered_points,
            'mask': mask
        })

    print(f"Filtered down to {len(cartons)} valid carton candidates.")
    
    # 5. Pick Sequencing (Sort by Z ascending - closest first)
    cartons.sort(key=lambda c: c['centroid'][2])
    
    print("\n--- PICK SEQUENCE ---")
    for idx, c in enumerate(cartons):
        cx, cy, cz = c['centroid']
        yaw_deg = np.degrees(c['yaw'])
        print(f"Pick #{idx+1} | Mask ID: {c['id']} | Centroid: ({cx:.3f}, {cy:.3f}, {cz:.3f}) | Yaw: {yaw_deg:.1f} deg")

    # 6. Visualization
    vis_img = color_img_resized.copy()
    
    full_pcd = o3d.geometry.PointCloud()
    
    colors = [
        (0, 255, 0), (255, 0, 0), (0, 0, 255), 
        (255, 255, 0), (0, 255, 255), (255, 0, 255)
    ]
    
    for idx, c in enumerate(cartons):
        color = colors[idx % len(colors)]
        
        # Draw 2D Overlay
        vis_mask = c['mask'].astype(np.uint8) * 255
        contours, _ = cv2.findContours(vis_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis_img, contours, -1, color, 3)
        
        # Center of mask
        M = cv2.moments(vis_mask)
        if M["m00"] != 0:
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])
            cv2.putText(vis_img, f"#{idx+1}", (cX, cY), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)

        # Build 3D Point Cloud for Visualization
        box_pcd = o3d.geometry.PointCloud()
        box_pcd.points = o3d.utility.Vector3dVector(c['points'])
        
        # Assign color (normalized 0-1 for open3d)
        np_color = np.array([color[2], color[1], color[0]]) / 255.0 # BGR to RGB
        box_pcd.colors = o3d.utility.Vector3dVector(np.tile(np_color, (len(c['points']), 1)))
        
        full_pcd += box_pcd

    output_path = os.path.join(args.dataset, f"output_{args.sample}.png")
    cv2.imwrite(output_path, vis_img)
    print(f"\nSaved 2D Visualization to {output_path}")

    # Note: o3d.visualization.draw_geometries([full_pcd]) is commented out to avoid blocking in headless envs.
    # Uncomment below to view 3D point cloud interactively.
    # print("Opening 3D Point Cloud visualization...")
    # o3d.visualization.draw_geometries([full_pcd])

if __name__ == "__main__":
    main()
