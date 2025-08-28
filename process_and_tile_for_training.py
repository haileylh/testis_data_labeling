import os
import json
import matplotlib.pyplot as plt
import glob
from pathlib import Path
import rasterio
from rasterio.enums import Resampling
import re
from PIL import Image
import lazyslide as zs
from wsidata import open_wsi
import marsilea as ma
import marsilea.plotter as mp
from scipy.stats import zscore
import scanpy as sc

def process_all_wsi_files():
    """
    Process all WSI files in the pyramidal_tiffs folder through the complete pipeline:
    1. Load WSI with correct MPP
    2. Find tissue
    3. Save slide overview
    4. Tile the tissue
    5. Save tiles overview
    6. Save as .zarr
    """
    
    # Load MPP values from the saved file
    mpp_file_path = '/Users/haileyhollins/VSCodeProjects/gagnon/lazyslide_4/wsi/mpp_values.json'
    try:
        with open(mpp_file_path, 'r') as f:
            mpp_values = json.load(f)
        print(f"✅ Loaded MPP values for {len(mpp_values)} files")
    except FileNotFoundError:
        print(f"❌ MPP values file not found: {mpp_file_path}")
        return
    except json.JSONDecodeError:
        print(f"❌ Error reading MPP values file: {mpp_file_path}")
        return
    
    # Find all pyramidal TIFF files
    pyramidal_dir = 'wsi/pyramidal_tiffs'
    tiff_pattern = os.path.join(pyramidal_dir, '*_pyramidal.tif')
    tiff_files = glob.glob(tiff_pattern)
    
    if not tiff_files:
        print(f"❌ No pyramidal TIFF files found in {pyramidal_dir}")
        return
    
    print(f"📁 Found {len(tiff_files)} pyramidal TIFF files to process")
    
    # Create output directories
    os.makedirs("wsi/slide_overview", exist_ok=True)
    os.makedirs("wsi/tiles_overview", exist_ok=True)
    os.makedirs("wsi/processed_data", exist_ok=True)
    print("✅ Created output directories")
    
    # Process each file
    successful_files = []
    failed_files = []
    
    for i, tiff_path in enumerate(tiff_files, 1):
        # Extract filename without the '_pyramidal.tif' suffix
        filename = Path(tiff_path).stem.replace('_pyramidal', '')
        print(f"\n{'='*60}")
        print(f"Processing file {i}/{len(tiff_files)}: {filename}")
        print(f"{'='*60}")
        
        try:
            # Check if MPP value exists for this file
            if filename not in mpp_values:
                print(f"⚠️  MPP value not found for '{filename}'")
                print("Available MPP keys:")
                for key in list(mpp_values.keys())[:5]:  # Show first 5 keys
                    print(f"  - '{key}'")
                if len(mpp_values) > 5:
                    print(f"  ... and {len(mpp_values) - 5} more")
                failed_files.append((filename, "MPP not found"))
                continue
            
            # Get MPP and open WSI
            mpp = mpp_values[filename]
            print(f"📏 Loaded MPP: {mpp} µm/pixel")
            
            # Open WSI
            wsi_path = tiff_path
            print(f"🔍 Opening: {wsi_path}")
            wsi = open_wsi(wsi_path)
            
            # Set the correct MPP
            wsi.set_mpp(mpp)
            print(f"✅ Set MPP to {mpp}")
            print(f"📊 WSI Properties: {wsi.properties}")
            
            # Step 1: Find tissues
            print("🔬 Finding tissues...")
            zs.pp.find_tissues(
                wsi,
                blur_ksize=5,
                threshold=3,
                morph_n_iter=2,
                morph_ksize=5,
                min_tissue_area=5e-4,
                min_hole_area=1e-6
            )
            print("✅ Tissue detection completed")
            
            # Step 2: Save slide overview
            print("💾 Saving slide overview...")
            plt.figure(figsize=(12, 8))
            zs.pl.tissue(wsi)
            overview_path = f"wsi/slide_overview/{filename}_overview.png"
            plt.savefig(overview_path, dpi=300, bbox_inches='tight')
            plt.close()  # Close the figure to free memory
            print(f"✅ Saved slide overview: {overview_path}")
            
            # Step 3: Tile tissues
            print("🧩 Tiling tissues...")
            zs.pp.tile_tissues(wsi, 500, background_filter=True, background_fraction=0.9)
            
            # Check tile count
            if 'tiles' in wsi.shapes:
                tile_count = len(wsi.shapes['tiles'])
                print(f"📊 Number of tiles in shapes: {tile_count}")
            elif 'tiles' in wsi.points:
                tile_count = len(wsi.points['tiles'])
                print(f"📊 Number of tiles in points: {tile_count}")
            else:
                tile_keys = [key for key in wsi.keys() if 'tile' in key.lower()]
                print(f"🔍 Tiles found in: {tile_keys}")
                tile_count = "unknown"
            
            # Step 4: Save tiles overview with numbers
            print("💾 Saving tiles overview...")
            plt.figure(figsize=(12, 8))
            zs.pl.tiles(wsi, linewidth=0.5)
            
            # Add tile numbers if possible
            try:
                # This is a placeholder - you'll need to adapt based on your zarrslide version
                # Some versions might have different ways to access tile coordinates and add annotations
                if hasattr(wsi, 'shapes') and 'tiles' in wsi.shapes:
                    tiles = wsi.shapes['tiles']
                    for idx, tile in enumerate(tiles):
                        # You might need to adjust this based on how tile coordinates are stored
                        # This is just an example of how you might add numbers
                        if hasattr(tile, 'centroid'):
                            plt.annotate(str(idx), tile.centroid, color='red', fontsize=8, ha='center')
                        elif hasattr(tile, 'bounds'):
                            # Calculate centroid from bounds
                            x = (tile.bounds[0] + tile.bounds[2]) / 2
                            y = (tile.bounds[1] + tile.bounds[3]) / 2
                            plt.annotate(str(idx), (x, y), color='red', fontsize=8, ha='center')
            except Exception as e:
                print(f"⚠️  Could not add tile numbers: {e}")
            
            tiles_overview_path = f"wsi/tiles_overview/{filename}_tiles.png"
            plt.savefig(tiles_overview_path, dpi=300, bbox_inches='tight')
            plt.close()  # Close the figure to free memory
            print(f"✅ Saved tiles overview: {tiles_overview_path}")
            
            # Step 5: Save as .zarr
            print("💾 Saving as .zarr...")
            store_path = f"wsi/processed_data/{filename}.zarr"
            wsi.write(store_path)
            print(f"✅ Saved .zarr file: {store_path}")
            
            successful_files.append(filename)
            print(f"🎉 Successfully processed: {filename}")
            
        except Exception as e:
            error_msg = f"Error processing {filename}: {str(e)}"
            print(f"❌ {error_msg}")
            failed_files.append((filename, str(e)))
            continue
    
    # Final summary
    print(f"\n{'='*60}")
    print("PROCESSING SUMMARY")
    print(f"{'='*60}")
    print(f"✅ Successfully processed: {len(successful_files)} files")
    print(f"❌ Failed to process: {len(failed_files)} files")
    
    if successful_files:
        print(f"\n📋 Successful files:")
        for filename in successful_files:
            print(f"  - {filename}")
    
    if failed_files:
        print(f"\n📋 Failed files:")
        for filename, error in failed_files:
            print(f"  - {filename}: {error}")
    
    print(f"\n📁 Output locations:")
    print(f"  - Slide overviews: wsi/slide_overview/")
    print(f"  - Tiles overviews: wsi/tiles_overview/")
    print(f"  - Zarr files: wsi/processed_data/")
    
    return successful_files, failed_files

# Alternative function to process specific files only
def process_specific_files(file_list):
    """
    Process only specific files from a list
    
    Args:
        file_list (list): List of filenames (without _pyramidal.tif suffix)
    """
    print(f"🎯 Processing {len(file_list)} specific files...")
    
    # Load MPP values
    with open('/Users/haileyhollins/VSCodeProjects/gagnon/lazyslide_4/wsi/mpp_values.json', 'r') as f:
        mpp_values = json.load(f)
    
    # Create output directories
    os.makedirs("wsi/slide_overview", exist_ok=True)
    os.makedirs("wsi/tiles_overview", exist_ok=True)
    os.makedirs("wsi/processed_data", exist_ok=True)
    
    successful_files = []
    failed_files = []
    
    for filename in file_list:
        print(f"\n📄 Processing: {filename}")
        try:
            if filename not in mpp_values:
                print(f"❌ MPP value not found for '{filename}'")
                failed_files.append((filename, "MPP not found"))
                continue
            
            # Process the file (same logic as above)
            # ... [rest of the processing logic from the main function]
            
        except Exception as e:
            print(f"❌ Error processing {filename}: {str(e)}")
            failed_files.append((filename, str(e)))
    
    return successful_files, failed_files

if __name__ == "__main__":
    # Process all files
    successful, failed = process_all_wsi_files()
    
    # Or process specific files:
    # specific_files = ['08_24_25_fertile1_40_05_N0000000_BF Color_1-37x38', 'another_filename']
    # successful, failed = process_specific_files(specific_files)