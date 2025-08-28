import numpy as np
import pandas as pd
import napari
import json
import time
import re
import os
import glob
import random
from pathlib import Path
import lazyslide as zs
from wsidata import open_wsi

# Check for Qt widgets
try:
    from qtpy.QtWidgets import QWidget, QVBoxLayout, QPushButton, QComboBox, QLabel
    from qtpy.QtCore import QTimer
    HAS_QT = True
except ImportError:
    HAS_QT = False

class TrainingDataAnnotator:
    def __init__(self, zarr_directory="wsi/processed_data", total_tiles=50, random_seed=42, 
                 session_name=None, output_dir="training_ML_dataset", tiff_directory="wsi/pyramidal_tiffs"):
        """
        Initialize the training data annotator
        
        Args:
            zarr_directory: Directory containing .zarr files
            total_tiles: Total number of tiles to randomly sample across ALL slides
            random_seed: Random seed for reproducible sampling
            session_name: Name for this annotation session (auto-generated if None)
            output_dir: Directory to store training data and session files
            tiff_directory: Directory containing the original TIFF files
        """
        self.zarr_directory = zarr_directory
        self.tiff_directory = tiff_directory
        self.total_tiles = total_tiles
        self.random_seed = random_seed
        self.output_dir = output_dir
        
        # Create output directory
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Session management
        if session_name is None:
            timestamp = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
            self.session_name = f"annotation_session_{timestamp}"
        else:
            self.session_name = session_name
            
        self.session_file = os.path.join(self.output_dir, f"{self.session_name}.json")
        self.progress_file = os.path.join(self.output_dir, f"{self.session_name}_progress.json")
        self.annotations = []
        self.cell_types = [
            'spermatogonia_A', 
            'spermatogonia_B', 
            'spermatocytes_primary',
            'spermatocytes_secondary', 
            'spermatids',
            'sertoli_cells',
            'other'
        ]
        self.current_cell_type = self.cell_types[0]
        
        # Training data specific attributes
        self.all_tiles = []  # All available tiles from all slides
        self.sampled_tiles = []  # Randomly selected subset
        self.current_sample_idx = 0
        self.viewer = None
        self.points_layer = None
        
        # Load and sample tiles (or resume session)
        if self._load_existing_session():
            print(f"📂 Resumed existing session: {self.session_name}")
        else:
            print(f"🆕 Starting new session: {self.session_name}")
            self._load_and_sample_tiles()
            self._save_session()
        
    def _load_existing_session(self):
        """Try to load an existing annotation session"""
        try:
            if os.path.exists(self.session_file):
                with open(self.session_file, 'r') as f:
                    session_data = json.load(f)
                
                # Restore session state
                self.total_tiles = session_data.get('total_tiles', self.total_tiles)
                self.random_seed = session_data.get('random_seed', self.random_seed)
                self.annotations = session_data.get('annotations', [])
                
                # Load sampled tiles info (without WSI objects)
                sampled_tiles_info = session_data.get('sampled_tiles', [])
                
                # Reconstruct sampled tiles with WSI objects
                self.sampled_tiles = []
                self.all_tiles = []
                
                print(f"🔄 Loading {len(sampled_tiles_info)} tiles from session...")
                
                # Group tiles by slide to minimize WSI loading
                tiles_by_slide = {}
                for tile_info in sampled_tiles_info:
                    slide_path = tile_info['slide_path']
                    if slide_path not in tiles_by_slide:
                        tiles_by_slide[slide_path] = []
                    tiles_by_slide[slide_path].append(tile_info)
                
                # Load WSI objects for each slide
                for slide_path, slide_tiles in tiles_by_slide.items():
                    try:
                        # Extract slide name and construct TIFF path
                        slide_name = Path(slide_path).stem
                        tiff_path = os.path.join(self.tiff_directory, f"{slide_name}_pyramidal.tif")
                        
                        # Load WSI using the correct pattern
                        if os.path.exists(tiff_path):
                            wsi = open_wsi(tiff_path, store=slide_path)
                        else:
                            print(f"      ⚠️ Source TIFF not found for {slide_path}: {tiff_path}")
                            continue
                        
                        # Get tiles data
                        tiles_data = self._get_tiles_from_shapes(wsi)
                        
                        # Restore tile info with WSI objects
                        for tile_info in slide_tiles:
                            tile_info['wsi'] = wsi
                            tile_info['tiles_data'] = tiles_data
                            self.sampled_tiles.append(tile_info)
                            
                    except Exception as e:
                        print(f"      ⚠️ Error reloading slide {slide_path}: {e}")
                        continue
                
                # Load progress
                self.current_sample_idx = 0
                if os.path.exists(self.progress_file):
                    with open(self.progress_file, 'r') as f:
                        progress_data = json.load(f)
                        self.current_sample_idx = progress_data.get('current_sample_idx', 0)
                
                print(f"✅ Session loaded - {len(self.annotations)} annotations, resume at sample {self.current_sample_idx + 1}")
                return True
                
        except Exception as e:
            print(f"⚠️ Error loading session: {e}")
            
        return False
    
    def _save_session(self):
        """Save current annotation session"""
        try:
            # Prepare sampled tiles data (without WSI objects which can't be serialized)
            sampled_tiles_serializable = []
            for tile_info in self.sampled_tiles:
                tile_copy = tile_info.copy()
                # Remove non-serializable objects
                tile_copy.pop('wsi', None)
                tile_copy.pop('tiles_data', None)
                sampled_tiles_serializable.append(tile_copy)
            
            session_data = {
                'session_name': self.session_name,
                'zarr_directory': self.zarr_directory,
                'total_tiles': self.total_tiles,
                'random_seed': self.random_seed,
                'sampled_tiles': sampled_tiles_serializable,
                'annotations': self.annotations,
                'created_timestamp': pd.Timestamp.now().isoformat(),
                'total_sampled': len(self.sampled_tiles)
            }
            
            with open(self.session_file, 'w') as f:
                json.dump(session_data, f, indent=2)
                
            # Save progress separately
            progress_data = {
                'current_sample_idx': self.current_sample_idx,
                'total_samples': len(self.sampled_tiles),
                'annotations_count': len(self.annotations),
                'last_updated': pd.Timestamp.now().isoformat()
            }
            
            with open(self.progress_file, 'w') as f:
                json.dump(progress_data, f, indent=2)
                
        except Exception as e:
            print(f"⚠️ Error saving session: {e}")

    def _load_and_sample_tiles(self):
        """Load all zarr files, collect all tiles, then randomly sample from the entire pool"""
        print(f"🔍 Loading .zarr files from: {self.zarr_directory}")
        
        # Find all .zarr files
        zarr_pattern = os.path.join(self.zarr_directory, "*.zarr")
        zarr_files = glob.glob(zarr_pattern)
        
        if not zarr_files:
            print(f"❌ No .zarr files found in {self.zarr_directory}")
            return
        
        print(f"📁 Found {len(zarr_files)} .zarr files")
        
        # Set random seed for reproducible sampling
        if self.random_seed:
            random.seed(self.random_seed)
            np.random.seed(self.random_seed)
        
        # First pass: collect ALL tiles from ALL slides
        print(f"📊 Collecting all tiles from all slides...")
        slide_tile_counts = {}
        
        for zarr_path in zarr_files:
            slide_name = Path(zarr_path).stem  # Remove .zarr extension
            print(f"   Processing slide: {slide_name}")
            
            try:
                # Load WSI from zarr - use the correct approach with store parameter
                # Extract the original filename from the zarr path to find the source TIFF
                slide_name = Path(zarr_path).stem  # Remove .zarr extension
                
                # Construct the original TIFF path
                tiff_path = os.path.join(self.tiff_directory, f"{slide_name}_pyramidal.tif")
                
                # Check if TIFF exists
                if not os.path.exists(tiff_path):
                    print(f"      ❌ Source TIFF not found: {tiff_path}")
                    slide_tile_counts[slide_name] = 0
                    continue
                
                # Load WSI using the correct pattern: open_wsi(tiff_path, store=zarr_path)
                wsi = open_wsi(tiff_path, store=zarr_path)
                print(f"      ✅ Loaded WSI with store: {zarr_path}")
                
                # Get tiles data
                tiles_data = self._get_tiles_from_shapes(wsi)
                if tiles_data is None or len(tiles_data) == 0:
                    print(f"      ⚠️ No tiles found in {slide_name}")
                    slide_tile_counts[slide_name] = 0
                    continue
                
                total_tiles_in_slide = len(tiles_data)
                slide_tile_counts[slide_name] = total_tiles_in_slide
                print(f"      Found {total_tiles_in_slide} tiles")
                
                # Add all tiles from this slide to the pool
                for tile_idx in range(total_tiles_in_slide):
                    tile_info = {
                        'slide_name': slide_name,
                        'slide_path': zarr_path,
                        'wsi': wsi,  # Keep reference to loaded WSI
                        'tiles_data': tiles_data,
                        'tile_idx': tile_idx,
                        'global_tile_idx': len(self.all_tiles)  # Unique ID across all slides
                    }
                    self.all_tiles.append(tile_info)
                    
            except Exception as e:
                print(f"      ❌ Error processing {slide_name}: {e}")
                slide_tile_counts[slide_name] = 0
                continue
        
        # Summary of tile collection
        total_available_tiles = len(self.all_tiles)
        print(f"\n📋 TILE COLLECTION SUMMARY:")
        print(f"   Total slides processed: {len(zarr_files)}")
        print(f"   Total available tiles: {total_available_tiles}")
        
        for slide_name, count in slide_tile_counts.items():
            percentage = (count / total_available_tiles * 100) if total_available_tiles > 0 else 0
            print(f"   {slide_name}: {count} tiles ({percentage:.1f}%)")
        
        if total_available_tiles == 0:
            print("❌ No tiles were found in any slide!")
            return
        
        # Second pass: randomly sample from the entire pool
        n_sample = min(self.total_tiles, total_available_tiles)
        print(f"\n🎲 Randomly sampling {n_sample} tiles from {total_available_tiles} available tiles...")
        
        # Random sampling across ALL tiles
        sampled_indices = random.sample(range(total_available_tiles), n_sample)
        sampled_indices.sort()  # Keep in order for easier navigation
        
        self.sampled_tiles = [self.all_tiles[i] for i in sampled_indices]
        
        # Add global sample index to each sampled tile
        for i, tile_info in enumerate(self.sampled_tiles):
            tile_info['global_sample_idx'] = i
        
        # Show sampling results by slide
        print(f"\n📊 SAMPLING RESULTS:")
        print(f"   Requested tiles: {self.total_tiles}")
        print(f"   Actual sampled: {len(self.sampled_tiles)}")
        
        # Count samples by slide
        sampled_by_slide = {}
        for tile_info in self.sampled_tiles:
            slide_name = tile_info['slide_name']
            sampled_by_slide[slide_name] = sampled_by_slide.get(slide_name, 0) + 1
        
        print(f"\n📈 Sampled tiles by slide:")
        for slide_name, count in sampled_by_slide.items():
            total_in_slide = slide_tile_counts[slide_name]
            percentage = (count / total_in_slide * 100) if total_in_slide > 0 else 0
            sample_percentage = (count / len(self.sampled_tiles) * 100) if len(self.sampled_tiles) > 0 else 0
            print(f"   {slide_name}: {count} tiles ({percentage:.1f}% of slide, {sample_percentage:.1f}% of sample)")
        
        if len(self.sampled_tiles) == 0:
            print("❌ No tiles were successfully sampled!")
        else:
            # Save session after successful sampling
            self._save_session()
    
    def _get_tiles_from_shapes(self, wsi):
        """Extract tile information from WSI shapes"""
        try:
            shapes = wsi.shapes
            if 'tiles' in shapes:
                return shapes['tiles']
            return None
        except Exception as e:
            print(f"Error extracting tiles: {e}")
            return None
    
    def get_tile_bounds(self, tile_row):
        """Extract bounding box from polygon geometry"""
        try:
            polygon = tile_row.iloc[2]
            polygon_str = str(polygon)
            
            if 'POLYGON' in polygon_str:
                coords_match = re.search(r'POLYGON \(\(([^)]+)\)\)', polygon_str)
                if coords_match:
                    coords_str = coords_match.group(1)
                    coord_pairs = coords_str.split(', ')
                    xs, ys = [], []
                    for pair in coord_pairs:
                        x, y = map(float, pair.split())
                        xs.append(x)
                        ys.append(y)
                    
                    return {
                        'x': int(min(xs)),
                        'y': int(min(ys)),
                        'width': int(max(xs) - min(xs)),
                        'height': int(max(ys) - min(ys))
                    }
        except Exception as e:
            print(f"Error extracting bounds: {e}")
        return None
    
    def _read_tile_region(self, wsi, tile_bounds):
        """Read image data for a tile region"""
        try:
            tile_image = wsi.read_region(
                tile_bounds['x'], 
                tile_bounds['y'],
                tile_bounds['width'], 
                tile_bounds['height'],
                level=0
            )
            
            if hasattr(tile_image, 'values'):
                img_array = tile_image.values
            else:
                img_array = np.array(tile_image)
            
            if len(img_array.shape) > 3:
                img_array = np.squeeze(img_array)
            if len(img_array.shape) == 3 and img_array.shape[0] <= 4:
                img_array = np.transpose(img_array, (1, 2, 0))
            
            return img_array
        except Exception as e:
            print(f"Error reading tile: {e}")
            return None

    def create_sidebar(self):
        """Create sidebar widget with training-specific information"""
        if not HAS_QT:
            return None
            
        widget = QWidget()
        layout = QVBoxLayout()
        
        # Title and progress
        self.title_label = QLabel("Training Data Annotation")
        self.title_label.setStyleSheet("font-weight: bold; font-size: 16px;")
        
        # Session info
        self.session_label = QLabel(f"Session: {self.session_name}")
        self.session_label.setStyleSheet("font-size: 10px; color: #888;")
        
        # Progress info with session details
        self.progress_label = QLabel(f"Sample 1/{len(self.sampled_tiles)}")
        self.progress_label.setStyleSheet("font-size: 14px; color: #666;")
        
        # Slide info
        self.slide_label = QLabel("Slide: Loading...")
        self.slide_label.setStyleSheet("font-size: 12px; color: #333; font-weight: bold;")
        
        # Tile info
        self.tile_label = QLabel("Tile: Loading...")
        self.tile_label.setStyleSheet("font-size: 12px; color: #333;")
        
        # Cell type
        cell_label = QLabel("Cell Type:")
        self.cell_combo = QComboBox()
        self.cell_combo.addItems(self.cell_types)
        self.cell_combo.currentTextChanged.connect(self.change_cell_type)
        
        # Counter
        self.counter_label = QLabel("Points: 0")
        self.counter_label.setStyleSheet("font-size: 14px; font-weight: bold; color: #0066cc;")
        
        # Instructions
        instructions = QLabel(
            "Training Data Instructions:\n"
            "• Random sample across ALL slides\n"
            "• Click on cells to annotate\n"
            "• Annotations include slide info\n"
            "• Use 'Save & Next' to continue\n"
            "• Export creates training dataset"
        )
        instructions.setWordWrap(True)
        instructions.setStyleSheet("font-size: 10px; color: #666; background: #f5f5f5; padding: 8px; border-radius: 4px;")
        
        # Buttons
        self.force_setup_btn = QPushButton("🔧 Fix Layer Setup")
        self.force_setup_btn.clicked.connect(self.force_layer_setup)
        self.force_setup_btn.setStyleSheet("background-color: #FF9800; color: white; padding: 6px;")
        
        self.refresh_btn = QPushButton("🔄 Update Count")
        self.refresh_btn.clicked.connect(self.manual_update_count)
        self.refresh_btn.setStyleSheet("background-color: #2196F3; color: white; padding: 6px;")
        
        self.save_next_btn = QPushButton("Save & Next →")
        self.save_next_btn.clicked.connect(self.save_and_next)
        self.save_next_btn.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold; padding: 8px;")
        
        self.clear_btn = QPushButton("Clear Points")
        self.clear_btn.clicked.connect(self.clear_points)
        
        self.export_btn = QPushButton("💾 Save Progress")
        self.export_btn.clicked.connect(self.save_progress)
        self.export_btn.setStyleSheet("background-color: #9C27B0; color: white; padding: 8px;")
        
        self.final_export_btn = QPushButton("Export Final Dataset")
        self.final_export_btn.clicked.connect(self.export_training_data)
        self.final_export_btn.setStyleSheet("background-color: #FF5722; color: white; padding: 8px;")
        
        self.finish_btn = QPushButton("Finish & Export All")
        self.finish_btn.clicked.connect(self.finish_annotation)
        self.finish_btn.setStyleSheet("background-color: #f44336; color: white; padding: 8px;")
        
        # Layout
        layout.addWidget(self.title_label)
        layout.addWidget(self.session_label)
        layout.addWidget(self.progress_label)
        layout.addWidget(self.slide_label)
        layout.addWidget(self.tile_label)
        layout.addWidget(cell_label)
        layout.addWidget(self.cell_combo)
        layout.addWidget(self.counter_label)
        layout.addWidget(instructions)
        layout.addWidget(self.force_setup_btn)
        layout.addWidget(self.refresh_btn)
        layout.addWidget(self.save_next_btn)
        layout.addWidget(self.clear_btn)
        layout.addWidget(self.export_btn)
        layout.addWidget(self.final_export_btn)
        layout.addWidget(self.finish_btn)
        
        widget.setLayout(layout)
        return widget

    def start_annotation(self):
        """Start the training data annotation process"""
        if len(self.sampled_tiles) == 0:
            print("❌ No sampled tiles available for annotation!")
            return None

        # Start from saved progress or beginning
        if hasattr(self, 'current_sample_idx'):
            start_idx = self.current_sample_idx
        else:
            start_idx = 0
            self.current_sample_idx = 0

        # Create napari viewer
        self.viewer = napari.Viewer(
            title="Training Data Cell Annotation",
            show=True
        )

        # Add sidebar
        if HAS_QT:
            sidebar = self.create_sidebar()
            if sidebar:
                self.viewer.window.add_dock_widget(sidebar, area='right')

        # Load first sample (or resume from where left off)
        success = self.load_sample(start_idx)
        if success:
            print(f"\n🎯 TRAINING DATA ANNOTATION {'RESUMED' if start_idx > 0 else 'STARTED'}")
            print(f"📊 Total samples: {len(self.sampled_tiles)}")
            if start_idx > 0:
                print(f"🔄 Resuming from sample {start_idx + 1}")
                print(f"💾 Existing annotations: {len(self.annotations)}")
            print(f"🎲 Random seed: {self.random_seed}")
            print(f"🔬 Cell type: {self.current_cell_type}")
            print(f"📁 Output directory: {self.output_dir}")
            print(f"{'✅ Sidebar enabled' if HAS_QT else '⚠ No sidebar (install PyQt5)'}")
            try:
                self.viewer.window._qt_window.show()
                self.viewer.window._qt_window.raise_()
                self.viewer.window._qt_window.activateWindow()
            except:
                pass

        return self.viewer

    def load_sample(self, sample_idx):
        """Load a specific sampled tile"""
        try:
            if sample_idx >= len(self.sampled_tiles):
                print("Reached end of samples!")
                return False
            
            # Get sample info
            sample_info = self.sampled_tiles[sample_idx]
            wsi = sample_info['wsi']
            tiles_data = sample_info['tiles_data']
            tile_idx = sample_info['tile_idx']
            slide_name = sample_info['slide_name']
            
            # Get tile data
            tile_row = tiles_data.iloc[tile_idx]
            tile_bounds = self.get_tile_bounds(tile_row)
            tile_image = self._read_tile_region(wsi, tile_bounds)
            
            if tile_bounds is None or tile_image is None:
                print(f"Failed to load sample {sample_idx} (slide: {slide_name}, tile: {tile_idx})")
                return False
            
            # Clear all layers
            self.viewer.layers.clear()
            
            # Add image layer
            image_layer = self.viewer.add_image(
                tile_image, 
                name=f'{slide_name}_tile_{tile_idx}',
                colormap='gray',
                rendering='iso'
            )
            image_layer.interpolation = 'nearest'
            
            # Add points layer
            self.points_layer = self.viewer.add_points(
                name='cell_annotations',
                size=10,
                face_color='red'
            )
            
            # Store current sample info
            self.current_sample_idx = sample_idx
            self.current_sample_info = sample_info
            self.current_tile_bounds = tile_bounds
            
            # Setup layer selection
            self.setup_layer_with_retries()
            
            # Update UI
            self.update_ui()
            
            print(f"✅ Loaded sample {sample_idx + 1}/{len(self.sampled_tiles)}")
            print(f"   Slide: {slide_name}")
            print(f"   Tile: {tile_idx}")
            print(f"   Bounds: {tile_bounds}")
            
            return True
            
        except Exception as e:
            print(f"⚠ Error loading sample {sample_idx}: {e}")
            import traceback
            traceback.print_exc()
            return False

    def setup_layer_with_retries(self):
        """Setup layer selection with multiple retry attempts"""
        def attempt_setup():
            try:
                if self.points_layer and self.viewer:
                    self.viewer.layers.selection.clear()
                    self.viewer.layers.selection.add(self.points_layer)
                    self.viewer.layers.selection.active = self.points_layer
                    self.points_layer.mode = 'add'
                    
                    try:
                        self.points_layer.events.data.connect(self.on_points_changed)
                    except:
                        pass
                    
                    is_active = (self.viewer.layers.selection.active == self.points_layer)
                    is_add_mode = (self.points_layer.mode == 'add')
                    
                    print(f"🔧 Layer setup - Active: {is_active}, Add mode: {is_add_mode}")
                    return is_active and is_add_mode
                    
            except Exception as e:
                print(f"⚠️ Setup attempt failed: {e}")
                return False
        
        if attempt_setup():
            return
        
        if HAS_QT:
            QTimer.singleShot(50, attempt_setup)
            QTimer.singleShot(150, attempt_setup)
            QTimer.singleShot(300, attempt_setup)

    def force_layer_setup(self):
        """Force layer setup - called by button"""
        try:
            if self.points_layer:
                self.viewer.layers.selection.clear()
                self.viewer.layers.selection.add(self.points_layer)
                self.viewer.layers.selection.active = self.points_layer
                self.points_layer.mode = 'add'
                
                try:
                    self.points_layer.events.data.disconnect()
                except:
                    pass
                self.points_layer.events.data.connect(self.on_points_changed)
                
                self.manual_update_count()
                print("🔧 Forced layer setup complete!")
                return True
        except Exception as e:
            print(f"⚠ Force setup failed: {e}")
        return False

    def on_points_changed(self):
        """Called when points data changes"""
        self.manual_update_count()

    def manual_update_count(self):
        """Manually update the point counter"""
        try:
            if self.points_layer and HAS_QT and hasattr(self, 'counter_label'):
                count = len(self.points_layer.data)
                self.counter_label.setText(f"Points: {count}")
        except Exception as e:
            print(f"⚠ Count update failed: {e}")

    def update_ui(self):
        """Update UI elements with current sample info"""
        if HAS_QT:
            if hasattr(self, 'progress_label'):
                progress = self.current_sample_idx + 1
                total = len(self.sampled_tiles)
                self.progress_label.setText(f"Sample {progress}/{total}")
            
            if hasattr(self, 'slide_label'):
                slide_name = self.current_sample_info['slide_name']
                self.slide_label.setText(f"Slide: {slide_name}")
            
            if hasattr(self, 'tile_label'):
                tile_idx = self.current_sample_info['tile_idx']
                self.tile_label.setText(f"Tile: {tile_idx}")

    def change_cell_type(self, cell_type):
        """Change current cell type"""
        self.current_cell_type = cell_type
        print(f"🔬 Cell type: {cell_type}")

    def clear_points(self):
        """Clear all points"""
        if self.points_layer:
            self.points_layer.data = np.empty((0, 2))
            self.manual_update_count()
            print("🗑️ Cleared points")

    def save_progress(self):
        """Save current progress without exporting final dataset"""
        try:
            # Save current sample if it has annotations
            if self.points_layer and len(self.points_layer.data) > 0:
                self.save_current_sample()
            
            # Save session
            self._save_session()
            
            print(f"💾 Progress saved!")
            print(f"   Session: {self.session_name}")
            print(f"   Annotations: {len(self.annotations)}")
            print(f"   Current position: {self.current_sample_idx + 1}/{len(self.sampled_tiles)}")
            
            if HAS_QT and hasattr(self, 'export_btn'):
                # Temporarily change button text to show success
                original_text = self.export_btn.text()
                self.export_btn.setText("✅ Saved!")
                self.export_btn.setStyleSheet("background-color: #4CAF50; color: white; padding: 8px;")
                
                # Reset after 2 seconds
                def reset_button():
                    self.export_btn.setText(original_text)
                    self.export_btn.setStyleSheet("background-color: #9C27B0; color: white; padding: 8px;")
                
                if HAS_QT:
                    QTimer.singleShot(2000, reset_button)
                
        except Exception as e:
            print(f"❌ Error saving progress: {e}")

    def save_and_next(self):
        """Save current annotations and load next sample"""
        try:
            saved_count = self.save_current_sample()
            
            # Save progress after each sample
            self._save_session()
            
            next_idx = self.current_sample_idx + 1
            if next_idx < len(self.sampled_tiles):
                self.load_sample(next_idx)
            else:
                print("🎉 All samples completed!")
                if HAS_QT and hasattr(self, 'save_next_btn'):
                    self.save_next_btn.setText("Finished!")
                    self.save_next_btn.setEnabled(False)
                    
        except Exception as e:
            print(f"⚠ Save and next failed: {e}")

    def save_current_sample(self):
        """Save annotations for current sample"""
        if not self.points_layer:
            return 0
        
        points_data = self.points_layer.data
        if len(points_data) == 0:
            print("📋 No points to save")
            return 0
        
        sample_info = self.current_sample_info
        saved_count = 0
        
        for i in range(len(points_data)):
            try:
                point = points_data[i]
                y_coord = float(point[0])  # napari uses (y, x)
                x_coord = float(point[1])
                
                annotation = {
                    # Sample identification
                    'global_sample_idx': sample_info['global_sample_idx'],
                    'slide_name': sample_info['slide_name'],
                    'slide_path': sample_info['slide_path'],
                    
                    # Tile information
                    'tile_idx': sample_info['tile_idx'],
                    'tile_x': self.current_tile_bounds['x'],
                    'tile_y': self.current_tile_bounds['y'],
                    'tile_width': self.current_tile_bounds['width'],
                    'tile_height': self.current_tile_bounds['height'],
                    
                    # Point coordinates
                    'local_x': x_coord,  # Within tile
                    'local_y': y_coord,  # Within tile
                    'global_x': self.current_tile_bounds['x'] + x_coord,  # WSI coordinates
                    'global_y': self.current_tile_bounds['y'] + y_coord,  # WSI coordinates
                    
                    # Annotation info
                    'cell_type': self.current_cell_type,
                    'annotation_timestamp': pd.Timestamp.now().isoformat(),
                    
                    # Training metadata
                    'is_training_data': True,
                    'random_seed': self.random_seed,
                    'total_tiles_requested': self.total_tiles,
                    'total_available_tiles': len(self.all_tiles)
                }
                self.annotations.append(annotation)
                saved_count += 1
                
            except Exception as e:
                print(f"⚠ Error processing point {i}: {e}")
                continue
        
        if saved_count > 0:
            self.points_layer.face_color = 'green'
            print(f"💾 Saved {saved_count} points from {sample_info['slide_name']}")
        
        return saved_count

    def export_training_data(self):
        """Export current annotations as training data"""
        if not self.annotations:
            print("⚠ No annotations to export!")
            return
        
        timestamp = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
        prefix = f"training_dataset_{timestamp}"
        json_file = os.path.join(self.output_dir, f"{prefix}.json")
        csv_file = os.path.join(self.output_dir, f"{prefix}.csv")
        
        # Create metadata
        metadata = {
            'export_timestamp': pd.Timestamp.now().isoformat(),
            'total_annotations': len(self.annotations),
            'total_tiles_sampled': self.total_tiles,
            'actual_tiles_sampled': len(self.sampled_tiles),
            'total_available_tiles': len(self.all_tiles),
            'random_seed': self.random_seed,
            'zarr_directory': self.zarr_directory,
            'annotated_samples': self.current_sample_idx + 1,
            'cell_types': self.cell_types
        }
        
        # Add slide summary
        df = pd.DataFrame(self.annotations)
        if len(df) > 0:
            slide_summary = df.groupby(['slide_name', 'cell_type']).size().unstack(fill_value=0)
            metadata['slide_summary'] = slide_summary.to_dict()
        
        # Save with metadata
        export_data = {
            'metadata': metadata,
            'annotations': self.annotations
        }
        
        with open(json_file, 'w') as f:
            json.dump(export_data, f, indent=2)
        
        # Save CSV (annotations only)
        df.to_csv(csv_file, index=False)
        
        print(f"\n🎉 TRAINING DATA EXPORTED!")
        print(f"📁 Files: {json_file}, {csv_file}")
        print(f"📊 Annotations: {len(self.annotations)}")
        
        if len(df) > 0:
            print(f"\n📋 Summary by slide:")
            summary = df.groupby(['slide_name', 'cell_type']).size().unstack(fill_value=0)
            print(summary)
            
            print(f"\n📊 Total by cell type:")
            cell_counts = df['cell_type'].value_counts()
            for cell_type, count in cell_counts.items():
                print(f"   {cell_type}: {count}")

    def finish_annotation(self):
        """Finish annotation and export all data"""
        # Save current sample if needed
        if self.points_layer and len(self.points_layer.data) > 0:
            self.save_current_sample()
        
        # Export training data
        self.export_training_data()

def create_training_dataset(zarr_directory="wsi/processed_data", total_tiles=50, random_seed=42, 
                          session_name=None, output_dir="training_ML_dataset", tiff_directory="wsi/pyramidal_tiffs"):
    """
    Create a training dataset by randomly sampling tiles across ALL slides
    
    Args:
        zarr_directory: Directory containing .zarr files from batch processing
        total_tiles: Total number of tiles to randomly sample across ALL slides combined
        random_seed: Random seed for reproducible sampling (set to None for random)
        session_name: Resume existing session or create new one with this name
        output_dir: Directory to store training data and session files
        tiff_directory: Directory containing the original TIFF files
    
    Returns:
        annotator: TrainingDataAnnotator instance
        viewer: napari viewer instance
    """
    print("=== TRAINING DATA CELL ANNOTATION SYSTEM ===")
    print(f"📁 Zarr directory: {zarr_directory}")
    print(f"📁 TIFF directory: {tiff_directory}")
    print(f"🎲 Total tiles to sample: {total_tiles}")
    print(f"🌱 Random seed: {random_seed}")
    print(f"📁 Output directory: {output_dir}")
    if session_name:
        print(f"🔄 Session name: {session_name}")

    annotator = TrainingDataAnnotator(
        zarr_directory=zarr_directory,
        total_tiles=total_tiles,
        random_seed=random_seed,
        session_name=session_name,
        output_dir=output_dir,
        tiff_directory=tiff_directory
    )

    if len(annotator.sampled_tiles) == 0:
        print("❌ No tiles were sampled!")
        return None, None

    viewer = annotator.start_annotation()
    return annotator, viewer

def list_sessions(output_dir="training_ML_dataset"):
    """List available annotation sessions"""
    if not os.path.exists(output_dir):
        print(f"❌ No sessions directory found: {output_dir}")
        return []
    
    session_files = glob.glob(os.path.join(output_dir, "annotation_session_*.json"))
    sessions = []
    
    print(f"📋 Available annotation sessions in {output_dir}:")
    
    for session_file in session_files:
        try:
            with open(session_file, 'r') as f:
                session_data = json.load(f)
            
            session_name = session_data['session_name']
            created = session_data.get('created_timestamp', 'Unknown')
            annotations = len(session_data.get('annotations', []))
            total_tiles = session_data.get('total_sampled', 0)
            
            # Check progress
            progress_file = session_file.replace('.json', '_progress.json')
            current_idx = 0
            if os.path.exists(progress_file):
                with open(progress_file, 'r') as f:
                    progress_data = json.load(f)
                    current_idx = progress_data.get('current_sample_idx', 0)
            
            completion = (current_idx / total_tiles * 100) if total_tiles > 0 else 0
            
            sessions.append({
                'session_name': session_name,
                'created': created,
                'annotations': annotations,
                'progress': f"{current_idx + 1}/{total_tiles} ({completion:.1f}%)",
                'file': session_file
            })
            
            print(f"  📄 {session_name}")
            print(f"     Created: {created}")
            print(f"     Progress: {current_idx + 1}/{total_tiles} ({completion:.1f}%)")
            print(f"     Annotations: {annotations}")
            
        except Exception as e:
            print(f"  ❌ Error reading {session_file}: {e}")
    
    return sessions

# Usage example when imported
if __name__ == "__main__":
    print("Training Data Cell Annotator with Session Management")
    print("\nUsage in Jupyter:")
    print("from training_data_annotator import create_training_dataset, list_sessions")
    print("\n# Start new session:")
    print("annotator, viewer = create_training_dataset(total_tiles=100)")
    print("\n# Resume existing session:")
    print("list_sessions()  # See available sessions")
    print("annotator, viewer = create_training_dataset(session_name='annotation_session_20231201_143022')")
    print("\n# Customize output location:")
    print("annotator, viewer = create_training_dataset(")
    print("    total_tiles=250,")
    print("    output_dir='my_training_data'")
    print(")")