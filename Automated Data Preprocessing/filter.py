import os
import pandas as pd
import numpy as np
import concurrent.futures
from sklearn.preprocessing import MinMaxScaler
from datetime import datetime
import shutil

# Define headers for the attacked and unattacked datasets
attacked_headers = [
    'sec', 'nanosec', 'frame_id', 'sec', 'nanosec', 'frame_id', 
    'position_n', 'position_e', 'position_d', 'va', 'alpha', 'beta', 
    'phi', 'theta', 'psi', 'chi', 'u', 'v', 'w', 'p', 'q', 'r', 
    'vg', 'wn', 'we', 'quaternion_w', 'quaternion_x', 'quaternion_y', 
    'quaternion_z', 'quat_valid', 'chi_deg', 'psi_deg', 'initial_lat', 
    'initial_lon', 'initial_alt', 'is_attacked', 'delta_position_n', 
    'delta_position_e', 'delta_position_d', 'attack_type'
]

unattacked_headers = [
    'sec', 'nanosec', 'frame_id', 'position_n', 'position_e', 'position_d',
    'va', 'alpha', 'beta', 'phi', 'theta', 'psi', 'chi', 'u', 'v', 'w',
    'p', 'q', 'r', 'vg', 'wn', 'we', 'quaternion_w', 'quaternion_x', 'quaternion_y',
    'quaternion_z', 'quat_valid', 'chi_deg', 'psi_deg', 'initial_lat',
    'initial_long', 'initial_alt'
]

def create_timestamped_output_dir(input_folder):
    """Create a timestamped output directory for processed files"""
    # More readable timestamp format with date and time
    timestamp = datetime.now().strftime("%b-%d-%Y_%H-%M-%S")
    output_dir = os.path.join(os.path.dirname(input_folder), f"processed_data_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)
    
    # Create subdirectories (removed trimmed_files)
    os.makedirs(os.path.join(output_dir, "anomalies"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "no_takeoff_flights"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "filtered_files"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "normalized_files", "CSV_Files"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "normalized_files", "NPY_Files"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "analysis"), exist_ok=True)
    
    return output_dir

def preprocess_file(filepath, headers, alt_threshold=-30):
    """
    Preprocess flight data by:
    1. Reading the original file
    2. Trimming rows until altitude reaches at least 30m (NED: position_d <= -30)
    3. Removing quaternion-related and duplicate columns
    4. Return the processed dataframe (without saving to trimmed folder)
    """
    
    try:
        # Get filename
        filename = os.path.basename(filepath)
        
        # Read the file
        df = pd.read_csv(filepath, header=None)
        
        # Apply headers based on the number of columns in the file
        if len(df.columns) == len(headers):
            df.columns = headers
        else:
            # Handle case where number of columns doesn't match header length
            print(f"Warning: Columns in {filename} ({len(df.columns)}) don't match expected headers ({len(headers)})")
            # Use as many headers as possible
            df.columns = headers[:len(df.columns)]

        # Check for duplicate columns and remove them
        _, unique_indices = np.unique(df.columns, return_index=True)
        df = df.iloc[:, sorted(unique_indices)]

        # Find the first index where altitude <= -30m (indicating 30m above ground in NED)
        valid_indices = df.index[df['position_d'] <= alt_threshold].tolist()
        
        if valid_indices:
            start_idx = valid_indices[0]
            post_ground_indices = df.index[(df.index > start_idx) & (df['position_d'] >= -1)].tolist()

            if post_ground_indices:
                end_idx = post_ground_indices[0]
                df = df.iloc[start_idx:end_idx].reset_index(drop=True)
                print(f"Trimmed rows before index {start_idx} and after index {end_idx} for {filename}")
            else:
                df = df.iloc[start_idx:].reset_index(drop=True)
                print(f"Trimmed {start_idx} rows from {filename}, no return-to-ground detected")
        else:
            print(f"No data above 30m altitude found in {filename}")

        # Remove quaternion columns (if present)
        quat_columns = ['quaternion_w', 'quaternion_x', 'quaternion_y', 'quaternion_z', 'quat_valid']
        columns_to_remove = [col for col in quat_columns if col in df.columns]
        if columns_to_remove:
            df = df.drop(columns=columns_to_remove, errors='ignore')
            print(f"Removed quaternion columns from {filename}")

        # Return the processed dataframe
        print(f"Processed: {filename}")
        return df, filename

    except Exception as e:
        print(f"Error processing {filename}: {e}")
        return None, None

def analyze_flight_data(df, filename):
    """Analyze flight data with a focus on detecting and characterizing attacks."""
    try:
        # Basic flight metrics
        dist = np.sqrt(df['position_n'].diff()**2 + df['position_e'].diff()**2).sum()
        avg_speed = df['va'].mean()
        alt_change = abs(df['position_d'].max() - df['position_d'].min())

        # Additional Metrics
        max_speed = df['va'].max()
        max_alt_change = abs(df['position_d'].diff()).max()
        flight_path_angle = np.degrees(np.arctan2(df['w'], np.sqrt(df['u']**2 + df['v']**2))).mean()

        # Compute minimum distance to the house (0.0, -1010.0, 10.0)
        house_coords = np.array([0.0, -1010.0, 10.0])
        missile_positions = np.column_stack((df['position_n'], df['position_e'], -df['position_d']))
        distances = np.linalg.norm(missile_positions - house_coords, axis=1)
        min_distance_to_house = np.min(distances)

        # Attack statistics
        attack_periods = 0
        attack_percentage = 0
        attack_types_str = 'None'
        position_deviation = np.nan
        significant_deviation = False

        # Check if the dataframe has attack information
        if 'is_attacked' in df.columns:
            attack_periods = df['is_attacked'].sum()
            attack_percentage = (attack_periods / len(df)) * 100

            # Get attack types
            if 'attack_type' in df.columns:
                attack_types = df[df['is_attacked'] == 1]['attack_type'].unique()
                attack_types_str = ', '.join(attack_types) if len(attack_types) > 0 else 'None'

            # Compute deviation statistics
            if all(col in df.columns for col in ['delta_position_n', 'delta_position_e', 'delta_position_d']):
                unattacked = df[df['is_attacked'] == 0]
                attacked = df[df['is_attacked'] == 1]

                if not unattacked.empty and not attacked.empty:
                    # Compute mean deviation of position changes
                    mean_unattacked = unattacked[['delta_position_n', 'delta_position_e', 'delta_position_d']].mean()
                    mean_attacked = attacked[['delta_position_n', 'delta_position_e', 'delta_position_d']].mean()

                    # Compute deviation magnitude
                    position_deviation = np.linalg.norm(mean_attacked - mean_unattacked)

                    # Compute standard deviation in unattacked trajectories
                    std_unattacked = unattacked[['delta_position_n', 'delta_position_e', 'delta_position_d']].std()
                    
                    # Threshold (1.5 * std_unattacked)
                    deviation_threshold = 1.5 * np.linalg.norm(std_unattacked)

                    # If deviation is significantly high, flag it
                    significant_deviation = position_deviation > deviation_threshold

        return {
            'Filename': filename,
            'Duration': df['sec'].max() - df['sec'].min(),
            'Distance': dist,
            'Avg_Speed': avg_speed,
            'Alt_Change': alt_change,
            'Is_Static': dist < 10,
            'Total_Attack_Duration': attack_periods,
            'Attack_Percentage': attack_percentage,
            'Attack_Types': attack_types_str,
            'Max_Speed': max_speed,
            'Max_Altitude': -df['position_d'].min(),
            'Max_Alt_Change': max_alt_change,
            'Flight_Path_Angle': flight_path_angle,
            'Min_Distance_To_House': min_distance_to_house,
            'Position_Deviation': position_deviation,
            'Significant_Deviation': significant_deviation
        }
    
    except Exception as e:
        print(f"Error analyzing {filename}: {e}")
        return None
    
def process_and_analyze_file(filepath, headers, output_folder):
    """Process, and analyze a single file, returning processed data."""
    try:
        # Preprocess the file (trim, quaternion removal)
        df, filename = preprocess_file(filepath, headers)
        
        # Analyze the preprocessed data
        if df is not None:
            analysis = analyze_flight_data(df, filename)
            # Return analysis results and the processed dataframe
            return analysis, df, filename, filepath
        else:
            return None, None, None, filepath
    except Exception as e:
        print(f"Error in complete processing of {os.path.basename(filepath)}: {e}")
        return None, None, None, filepath

def process_files_in_parallel(input_folder, output_folder, headers):
    """Process and analyze all CSV files in parallel."""
    files = [os.path.join(input_folder, f) for f in os.listdir(input_folder) if f.endswith('.csv')]
    
    processed_data = []  # Store (analysis, df, filename, original_path)
    
    with concurrent.futures.ThreadPoolExecutor() as executor:
        # Process and analyze files concurrently
        future_to_file = {
            executor.submit(process_and_analyze_file, filepath, headers, output_folder): filepath 
            for filepath in files
        }
        
        for future in concurrent.futures.as_completed(future_to_file):
            filepath = future_to_file[future]
            try:
                result = future.result()
                if result[0] is not None:  # If analysis was successful
                    processed_data.append(result)
            except Exception as e:
                print(f"Error processing {os.path.basename(filepath)}: {e}")
    
    return processed_data

def handle_anomalous_flights(output_folder, processed_data, altitude_threshold=100.0, velocity_threshold=80.0):
    """Identifies anomalous flights based on criteria and saves copies to anomalies folder."""
    summary_data = []
    anomalies_folder = os.path.join(output_folder, "anomalies")
    
    # Velocity columns to check
    velocity_columns = ['u', 'v', 'w', 'va', 'vg', 'wn', 'we', 'p', 'q', 'r']
    
    # Store anomalous data
    anomalous_data = []
    
    # Loop through all processed data
    for (analysis, df, filename, original_path) in processed_data:
        try:
            # Check if we have the dataframe
            if df is None:
                continue
                
            # Calculate max altitude
            max_altitude = -df['position_d'].min() if 'position_d' in df.columns else None  

            # Find max velocity among all velocity parameters
            max_velocity_reached = max(df[col].max() for col in velocity_columns if col in df.columns)
            
            # Check if flight meets any of the anomaly criteria
            if max_altitude > altitude_threshold or max_velocity_reached > velocity_threshold:
                
                print(f"Anomalous flight detected: {filename}")
                print(f"  Max altitude: {max_altitude if max_altitude else 'N/A'}m, Max velocity: {max_velocity_reached:.2f}m/s")
                
                # Save a copy of the processed data to the anomalies folder
                anomaly_file_path = os.path.join(anomalies_folder, filename)
                df.to_csv(anomaly_file_path, index=False)
                
                # Add to list of anomalous data
                anomalous_data.append((analysis, df, filename, original_path))
                
                # Collect summary information for the flight
                flight_summary = {
                    'Filename': filename,
                    'Max_Altitude': max_altitude,
                    'Max_Velocity': max_velocity_reached,
                    'Duration': df['sec'].max() - df['sec'].min() if 'sec' in df.columns else "Unknown",
                }
                summary_data.append(flight_summary)
            
        except Exception as e:
            print(f"Error analyzing {filename} for anomalies: {e}")
    
    # Create summary DataFrame and save it as a CSV file
    if summary_data:
        summary_df = pd.DataFrame(summary_data)
        summary_csv_path = os.path.join(anomalies_folder, "anomalies_summary.csv")
        summary_df.to_csv(summary_csv_path, index=False)
        print(f"Summary of anomalous flights saved to {summary_csv_path}")
    else:
        print("No anomalous flights identified.")
        
    return anomalous_data

def handle_no_takeoff_flights(output_folder, processed_data, threshold_altitude=5.0, threshold_airspeed=5.0, threshold_distance=20.0):
    """Identifies flights that never achieved meaningful takeoff and saves copies to no_takeoff folder."""
    summary_data = []
    no_takeoff_folder = os.path.join(output_folder, "no_takeoff_flights")
    
    # Store no takeoff data
    no_takeoff_data = []
    
    # Loop through all processed files
    for (analysis, df, filename, original_path) in processed_data:
        try:
            # Check if we have the dataframe
            if df is None:
                continue
                
            # Check maximum altitude (negative of position_d since d is positive downward)
            max_altitude = -df['position_d'].min()  # Max altitude = min of position_d
            
            # Check maximum airspeed
            max_airspeed = df['va'].max()
            
            # Calculate total horizontal distance
            dist_n = df['position_n'].max() - df['position_n'].min()
            dist_e = df['position_e'].max() - df['position_e'].min()
            total_distance = np.sqrt(dist_n**2 + dist_e**2)
            
            # Check if flight meets any of the no-takeoff criteria
            if (max_altitude < threshold_altitude or 
                max_airspeed < threshold_airspeed or 
                total_distance < threshold_distance):
                
                print(f"Flight didn't take off: {filename}")
                print(f"  Max altitude: {max_altitude:.2f}m, Max airspeed: {max_airspeed:.2f}m/s, Distance: {total_distance:.2f}m")
                
                # Save a copy of the processed data to the no_takeoff folder
                no_takeoff_file_path = os.path.join(no_takeoff_folder, filename)
                df.to_csv(no_takeoff_file_path, index=False)
                
                # Add to list of no_takeoff data
                no_takeoff_data.append((analysis, df, filename, original_path))
                
                # Collect summary information for the flight
                flight_summary = {
                    'Filename': filename,
                    'Max_Altitude': max_altitude,
                    'Max_Airspeed': max_airspeed,
                    'Total_Distance': total_distance,
                    'Duration': df['sec'].max() - df['sec'].min()
                }
                summary_data.append(flight_summary)
            
        except Exception as e:
            print(f"Error analyzing {filename} for takeoff: {e}")
    
    # Create summary DataFrame and save it as a CSV file
    if summary_data:
        summary_df = pd.DataFrame(summary_data)
        summary_csv_path = os.path.join(no_takeoff_folder, "no_takeoff_summary.csv")
        summary_df.to_csv(summary_csv_path, index=False)
        print(f"Summary of number of takeoff flights saved to {summary_csv_path}")
    else:
        print("No 'never took off' flights identified.")
        
    return no_takeoff_data

def create_filtered_dataset(output_folder, processed_data, anomalous_data, no_takeoff_data):
    """Creates filtered dataset by excluding anomalous and no_takeoff flights."""
    filtered_folder = os.path.join(output_folder, "filtered_files")
    
    # Get original paths from anomalous and no_takeoff data
    anomalous_paths = {item[3] for item in anomalous_data}
    no_takeoff_paths = {item[3] for item in no_takeoff_data}
    
    # Filter out anomalous and no_takeoff files
    filtered_data = []
    
    for item in processed_data:
        analysis, df, filename, original_path = item
        
        if original_path not in anomalous_paths and original_path not in no_takeoff_paths:
            filtered_data.append(item)
            
            # Save a copy to the filtered folder
            filtered_path = os.path.join(filtered_folder, filename)
            df.to_csv(filtered_path, index=False)
            print(f"Added to filtered dataset: {filename}")
    
    # Create a summary of filtered files
    summary_csv_path = os.path.join(filtered_folder, "filtered_files_summary.csv")
    
    filtered_summary = []
    for (analysis, df, filename, _) in filtered_data:
        try:
            # Basic flight info
            max_altitude = -df['position_d'].min() if 'position_d' in df.columns else None
            max_speed = df['va'].max() if 'va' in df.columns else None
            duration = df['sec'].max() - df['sec'].min() if 'sec' in df.columns else None
            
            # Attack info if available
            attack_present = 'is_attacked' in df.columns and df['is_attacked'].sum() > 0
            attack_percentage = 0
            if attack_present:
                attack_percentage = (df['is_attacked'].sum() / len(df)) * 100
            
            summary = {
                'Filename': filename,
                'Max_Altitude': max_altitude,
                'Max_Speed': max_speed,
                'Duration': duration,
                'Has_Attack_Data': attack_present,
                'Attack_Percentage': attack_percentage
            }
            filtered_summary.append(summary)
            
        except Exception as e:
            print(f"Error creating summary for {filename}: {e}")
    
    # Save summary
    if filtered_summary:
        summary_df = pd.DataFrame(filtered_summary)
        summary_df.to_csv(summary_csv_path, index=False)
        print(f"Summary of filtered files saved to {summary_csv_path}")
    
    return filtered_data

def normalize_and_store_data(output_folder, filtered_data):
    """Normalize and store filtered flight data"""
    csv_folder = os.path.join(output_folder, "normalized_files", "CSV_Files")
    npy_folder = os.path.join(output_folder, "normalized_files", "NPY_Files")
    
    for (_, df, filename, _) in filtered_data:
        try:
            # Remove columns with all zeros
            columns_to_remove = [col for col in df.columns if df[col].nunique() == 1 and df[col].unique()[0] == 0]
            df_cleaned = df.drop(columns=columns_to_remove, errors='ignore')

            # Exclude the first 3 columns (time-related data)
            first_three_columns = df_cleaned.iloc[:, :3]  # Preserve the first 3 columns
            numeric_columns = df_cleaned.iloc[:, 3:].select_dtypes(include=['number']).columns.tolist()  # Get numeric columns excluding first 3

            # Apply Min-Max Scaling to remaining numeric columns
            if numeric_columns:  # Ensure there are numeric columns to scale
                min_max_scaler = MinMaxScaler(feature_range=(0, 1))
                df_cleaned[numeric_columns] = min_max_scaler.fit_transform(df_cleaned[numeric_columns])

            # Combine back the first 3 columns with normalized data
            df_final = pd.concat([first_three_columns, df_cleaned.iloc[:, 3:]], axis=1)

            # Save as CSV
            csv_file_path = os.path.join(csv_folder, f"{os.path.splitext(filename)[0]}_normalized.csv")
            df_final.to_csv(csv_file_path, index=False)

            # Save as NPY
            npy_data = df_final.to_numpy()
            npy_file_path = os.path.join(npy_folder, f"{os.path.splitext(filename)[0]}_normalized.npy")
            np.save(npy_file_path, npy_data)
            print(f"Normalized and saved: {filename}")
            
        except Exception as e:
            print(f"Error normalizing {filename}: {e}")

def main():
    # Get input folder path
    input_folder = input("Please enter the folder path containing the CSV flight data files: ").strip()
    
    # Ensure the folder exists
    if not os.path.exists(input_folder):
        print(f"The folder path '{input_folder}' does not exist.")
        return
    
    # Ask if the data is attacked or unattacked
    while True:
        data_type = input("Is this dataset attacked or unattacked? (Enter 1 for attacked, 2 for unattacked): ").strip()
        if data_type == '1':
            print("Using attacked data headers.")
            headers = attacked_headers
            break
        elif data_type == '2':
            print("Using unattacked data headers.")
            headers = unattacked_headers
            break
        else:
            print("Invalid input. Please enter 1 for attacked or 2 for unattacked.")
    
    # Create timestamped output directory
    output_folder = create_timestamped_output_dir(input_folder)
    print(f"Created output directory: {output_folder}")
    
    # Process and analyze files
    print("Processing, trimming static starts, and analyzing flight data...")
    processed_data = process_files_in_parallel(input_folder, output_folder, headers)
    
    # Saving the analysis results to CSV
    if processed_data:
        analysis_results = [item[0] for item in processed_data if item[0] is not None]
        results_df = pd.DataFrame(analysis_results)
        results_path = os.path.join(output_folder, "analysis", "summary.csv")
        results_df.to_csv(results_path, index=False)
        print(f"Analysis results saved to {results_path}")

    # Handle anomalous flights
    print("Identifying anomalous flights...")
    anomalous_data = handle_anomalous_flights(output_folder, processed_data)

    # Handle no takeoff flights
    print("Identifying flights that never took off...")
    no_takeoff_data = handle_no_takeoff_flights(output_folder, processed_data)
    
    # Create filtered dataset (excludes anomalous and no_takeoff flights)
    print("Creating filtered dataset...")
    filtered_data = create_filtered_dataset(output_folder, processed_data, anomalous_data, no_takeoff_data)
    
    # Normalize filtered data
    print("Normalizing filtered data...")
    normalize_and_store_data(output_folder, filtered_data)
    
    # Final message indicating completion
    print(f"All operations completed successfully. Processed data saved to: {output_folder}")

if __name__ == "__main__":
    main()