"""CLI script for generating synthetic datasets.

Author: Sajadul Akash
Email: sajadulakash@gmail.com
Position: Junior Software Engineer (ML Applications) at FringeCore
"""


import argparse
import logging
from pathlib import Path
import sys
import cv2
import numpy as np
import random

logger = logging.getLogger(__name__)


def get_pixel_density(image):
    """
    Calculate the pixel density (average color values) of an image.
    
    Args:
        image: OpenCV image (BGR format)
        
    Returns:
        Dictionary with mean values for each channel
    """
    mean_b = np.mean(image[:, :, 0])
    mean_g = np.mean(image[:, :, 1])
    mean_r = np.mean(image[:, :, 2])
    
    return {
        'B': mean_b,
        'G': mean_g,
        'R': mean_r
    }


def match_pixel_density(image, target_density):
    """
    Match the pixel density of an image to target density values using gentle adjustment.
    
    Args:
        image: OpenCV image (BGR format)
        target_density: Dictionary with target B, G, R values
        
    Returns:
        Image with matched pixel density
    """
    # Get current density
    current_density = get_pixel_density(image)
    
    # Calculate adjustment factors with dampening to avoid extreme color shifts
    # Using a blend factor to make adjustments more subtle
    blend_factor = 0.5  # 0 = no change, 1 = full adjustment
    
    b_factor = 1 + blend_factor * ((target_density['B'] / (current_density['B'] + 1e-5)) - 1)
    g_factor = 1 + blend_factor * ((target_density['G'] / (current_density['G'] + 1e-5)) - 1)
    r_factor = 1 + blend_factor * ((target_density['R'] / (current_density['R'] + 1e-5)) - 1)
    
    # Limit the adjustment factors to prevent extreme color shifts
    b_factor = np.clip(b_factor, 0.7, 1.3)
    g_factor = np.clip(g_factor, 0.7, 1.3)
    r_factor = np.clip(r_factor, 0.7, 1.3)
    
    # Apply adjustment to each channel
    adjusted_image = image.copy().astype(float)
    adjusted_image[:, :, 0] = np.clip(adjusted_image[:, :, 0] * b_factor, 0, 255)
    adjusted_image[:, :, 1] = np.clip(adjusted_image[:, :, 1] * g_factor, 0, 255)
    adjusted_image[:, :, 2] = np.clip(adjusted_image[:, :, 2] * r_factor, 0, 255)
    
    return adjusted_image.astype(np.uint8)


def resize_product(product_image, background_image, scale_percentage=10):
    """
    Resize product image to a percentage of background image area.
    
    Args:
        product_image: OpenCV product image
        background_image: OpenCV background image
        scale_percentage: Percentage of background area (default 20%)
        
    Returns:
        Resized product image
    """
    bg_height, bg_width = background_image.shape[:2]
    prod_height, prod_width = product_image.shape[:2]
    
    # Calculate background area
    bg_area = bg_width * bg_height
    
    # Calculate target area (percentage of background area)
    target_area = (bg_area * scale_percentage) / 100
    
    # Calculate current product area
    prod_area = prod_width * prod_height
    
    # Calculate scale factor based on area
    # If target_area = scale_factor^2 * prod_area, then:
    # scale_factor = sqrt(target_area / prod_area)
    scale_factor = np.sqrt(target_area / prod_area)
    
    # Calculate new dimensions maintaining aspect ratio
    new_width = int(prod_width * scale_factor)
    new_height = int(prod_height * scale_factor)
    
    # Ensure minimum size
    new_width = max(new_width, 1)
    new_height = max(new_height, 1)
    
    resized = cv2.resize(product_image, (new_width, new_height), interpolation=cv2.INTER_AREA)
    return resized


def overlay_product(background, product, product_with_alpha=None):
    """
    Overlay product image randomly on background image.
    
    Args:
        background: Background OpenCV image
        product: Product OpenCV image
        product_with_alpha: Product image with alpha channel (for transparency)
        
    Returns:
        Composite image with same size as background
    """
    bg_height, bg_width = background.shape[:2]
    prod_height, prod_width = product.shape[:2]
    
    # Generate random position
    max_y = bg_height - prod_height
    max_x = bg_width - prod_width
    
    if max_y <= 0 or max_x <= 0:
        logger.warning("Product image is larger than background. Skipping overlay.")
        return background
    
    y_pos = random.randint(0, max_y)
    x_pos = random.randint(0, max_x)
    
    # Create a copy of background
    result = background.copy()
    
    # If product has alpha channel, use it for transparency
    if product_with_alpha is not None and product_with_alpha.shape[2] == 4:
        alpha = product_with_alpha[:, :, 3] / 255.0
        product_rgb = product_with_alpha[:, :, :3]
        
        for c in range(3):
            result[y_pos:y_pos+prod_height, x_pos:x_pos+prod_width, c] = \
                (alpha * product_rgb[:, :, c] + 
                 (1 - alpha) * result[y_pos:y_pos+prod_height, x_pos:x_pos+prod_width, c]).astype(np.uint8)
    else:
        # Direct overlay without transparency
        result[y_pos:y_pos+prod_height, x_pos:x_pos+prod_width] = product
    
    return result, (x_pos, y_pos, prod_width, prod_height)


def generate_yolo_annotation(image_height, image_width, bbox):
    """
    Generate YOLO format annotation from bounding box.
    
    Args:
        image_height: Height of image
        image_width: Width of image
        bbox: Tuple of (x, y, width, height)
        
    Returns:
        YOLO format string: "class_id center_x center_y width height"
    """
    x, y, w, h = bbox
    
    # Convert to center coordinates and normalize
    center_x = (x + w / 2) / image_width
    center_y = (y + h / 2) / image_height
    width_norm = w / image_width
    height_norm = h / image_height
    
    # Clamp values to [0, 1]
    center_x = np.clip(center_x, 0, 1)
    center_y = np.clip(center_y, 0, 1)
    width_norm = np.clip(width_norm, 0, 1)
    height_norm = np.clip(height_norm, 0, 1)
    
    return f"0 {center_x:.6f} {center_y:.6f} {width_norm:.6f} {height_norm:.6f}"


def generate_single_image(backgrounds_dir, products_dir, output_images_dir, output_labels_dir, image_index):
    """
    Generate a single synthetic image following the three-step process.
    
    Args:
        backgrounds_dir: Path to backgrounds folder
        products_dir: Path to products folder
        output_images_dir: Path to save generated images
        output_labels_dir: Path to save YOLO annotations
        image_index: Index for naming output files
        
    Returns:
        True if successful, False otherwise
    """
    try:
        # Step 1: Load background image and get pixel density
        bg_path = Path(backgrounds_dir)
        bg_files = sorted(list(bg_path.glob("*.jpg")) + list(bg_path.glob("*.png")))
        
        if not bg_files:
            logger.warning(f"No background images found in {backgrounds_dir}")
            return False
        
        background = cv2.imread(str(bg_files[0]))
        if background is None:
            logger.error(f"Failed to load background: {bg_files[0]}")
            return False
        
        bg_density = get_pixel_density(background)
        logger.debug(f"Step 1 - Background density: B={bg_density['B']:.2f}, G={bg_density['G']:.2f}, R={bg_density['R']:.2f}")
        
        # Step 2: Load product, resize to 20% of background, and match pixel density
        prod_path = Path(products_dir)
        prod_files = sorted(list(prod_path.glob("*.jpg")) + list(prod_path.glob("*.png")) + list(prod_path.glob("*.PNG")))
        
        if not prod_files:
            logger.warning(f"No product images found in {products_dir}")
            return False
        
        product = cv2.imread(str(prod_files[0]))
        if product is None:
            logger.error(f"Failed to load product: {prod_files[0]}")
            return False
        
        # Resize to 5% of background area
        resized_product = resize_product(product, background, scale_percentage=5)
        logger.debug(f"Step 2 - Product resized to {resized_product.shape[1]}x{resized_product.shape[0]}")
        
        # Match pixel density
        matched_product = match_pixel_density(resized_product, bg_density)
        logger.debug("Step 2 - Pixel density matched")
        
        # Step 3: Overlay product randomly on background and save
        composite, bbox = overlay_product(background, matched_product)
        
        bg_height, bg_width = background.shape[:2]
        
        # Save composite image
        output_img_path = Path(output_images_dir) / f"synthetic_{image_index:04d}.jpg"
        cv2.imwrite(str(output_img_path), composite)
        logger.debug(f"Step 3 - Saved composite image: {output_img_path}")
        
        # Save YOLO annotation
        annotation = generate_yolo_annotation(bg_height, bg_width, bbox)
        output_label_path = Path(output_labels_dir) / f"synthetic_{image_index:04d}.txt"
        with open(output_label_path, 'w') as f:
            f.write(annotation + "\n")
        logger.debug(f"Step 3 - Saved annotation: {output_label_path}")
        
        return True
        
    except Exception as e:
        logger.error(f"Error generating image {image_index}: {e}")
        return False


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Generate synthetic dataset with AugmentX"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--count",
        type=int,
        default=10,
        help="Number of synthetic images to generate"
    )
    parser.add_argument(
        "--backgrounds",
        type=str,
        default="data/backgrounds",
        help="Path to backgrounds folder"
    )
    parser.add_argument(
        "--products",
        type=str,
        default="data/products",
        help="Path to products folder"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/generated",
        help="Output directory for generated images"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    
    logger.info("="*60)
    logger.info("AugmentX Dataset Generation Started")
    logger.info("="*60)
    
    try:
        # Create output directories
        output_img_dir = Path(args.output) / "images"
        output_label_dir = Path(args.output) / "labels"
        output_img_dir.mkdir(parents=True, exist_ok=True)
        output_label_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Background folder: {args.backgrounds}")
        logger.info(f"Products folder: {args.products}")
        logger.info(f"Output folder: {args.output}")
        
        # Generate images
        successful = 0
        for i in range(args.count):
            logger.info(f"\nGenerating image {i+1}/{args.count}...")
            if generate_single_image(args.backgrounds, args.products, 
                                   str(output_img_dir), str(output_label_dir), i):
                successful += 1
        
        logger.info("="*60)
        logger.info(f"Generation Complete: {successful}/{args.count} images created")
        logger.info("="*60)
        
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=args.verbose)
        sys.exit(1)


if __name__ == "__main__":
    main()
