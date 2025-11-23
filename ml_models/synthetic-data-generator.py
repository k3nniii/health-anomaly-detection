"""
Synthetic Healthcare Network Traffic Data Generator - FIXED VERSION
Use this to create realistic training data while waiting for actual datasets
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

np.random.seed(42)
random.seed(42)

def generate_synthetic_healthcare_data(num_samples=50000, save_path='synthetic_iomt_data.csv'):
    """
    Generate synthetic healthcare network traffic data with attack patterns
    """
    
    print(f"Generating {num_samples} synthetic network flow samples...")
    
    # Attack types
    attack_types = ['Benign', 'DDoS', 'DoS', 'MQTT Attack', 'Spoofing', 
                   'Reconnaissance', 'Brute Force', 'Data Injection']
    
    # Medical device types
    device_types = ['Infusion Pump', 'Cardiac Monitor', 'Ventilator', 
                   'MRI Scanner', 'Blood Pressure Monitor', 'Glucose Meter',
                   'ECG Monitor', 'Pulse Oximeter', 'Anesthesia Machine', 
                   'Defibrillator']
    
    # Protocol types
    protocols = ['TCP', 'UDP', 'MQTT', 'HTTP', 'HTTPS', 'Bluetooth']
    
    data = []
    
    for i in range(num_samples):
        # Determine if this is benign or attack (70% benign, 30% attack)
        is_benign = random.random() < 0.7
        
        if is_benign:
            label = 'Benign'
            # Benign traffic characteristics
            duration = np.random.exponential(5)
            fwd_packets = np.random.poisson(50)
            bwd_packets = np.random.poisson(40)
            fwd_bytes = fwd_packets * np.random.randint(64, 1500)
            bwd_bytes = bwd_packets * np.random.randint(64, 1500)
            packet_length_mean = np.random.normal(800, 200)
            packet_length_std = np.random.normal(300, 50)
            flow_iat_mean = np.random.exponential(100)
            flow_iat_std = np.random.exponential(50)
            active_time = duration * np.random.uniform(0.6, 0.9)
            idle_time = duration - active_time
        else:
            label = random.choice(attack_types[1:])  # Exclude 'Benign'
            
            # Attack-specific patterns
            if label in ['DDoS', 'DoS']:
                # High packet rate, short duration
                duration = np.random.exponential(2)
                fwd_packets = np.random.poisson(500)
                bwd_packets = np.random.poisson(50)
                fwd_bytes = fwd_packets * np.random.randint(64, 200)
                bwd_bytes = bwd_packets * np.random.randint(64, 200)
                packet_length_mean = np.random.normal(100, 30)
                packet_length_std = np.random.normal(50, 10)
                flow_iat_mean = np.random.exponential(10)
                flow_iat_std = np.random.exponential(5)
                
            elif label == 'MQTT Attack':
                # MQTT-specific characteristics
                duration = np.random.exponential(3)
                fwd_packets = np.random.poisson(100)
                bwd_packets = np.random.poisson(80)
                fwd_bytes = fwd_packets * np.random.randint(50, 500)
                bwd_bytes = bwd_packets * np.random.randint(50, 500)
                packet_length_mean = np.random.normal(200, 50)
                packet_length_std = np.random.normal(80, 20)
                flow_iat_mean = np.random.exponential(50)
                flow_iat_std = np.random.exponential(25)
                
            elif label == 'Reconnaissance':
                # Port scanning pattern
                duration = np.random.exponential(10)
                fwd_packets = np.random.poisson(1000)
                bwd_packets = np.random.poisson(100)
                fwd_bytes = fwd_packets * np.random.randint(40, 100)
                bwd_bytes = bwd_packets * np.random.randint(40, 100)
                packet_length_mean = np.random.normal(60, 10)
                packet_length_std = np.random.normal(20, 5)
                flow_iat_mean = np.random.exponential(5)
                flow_iat_std = np.random.exponential(2)
                
            else:  # Other attacks
                duration = np.random.exponential(4)
                fwd_packets = np.random.poisson(150)
                bwd_packets = np.random.poisson(100)
                fwd_bytes = fwd_packets * np.random.randint(100, 1000)
                bwd_bytes = bwd_packets * np.random.randint(100, 1000)
                packet_length_mean = np.random.normal(500, 150)
                packet_length_std = np.random.normal(200, 50)
                flow_iat_mean = np.random.exponential(75)
                flow_iat_std = np.random.exponential(35)
            
            active_time = duration * np.random.uniform(0.3, 0.7)
            idle_time = duration - active_time
        
        # Additional features
        total_packets = fwd_packets + bwd_packets
        total_bytes = fwd_bytes + bwd_bytes
        
        # Calculate derived metrics
        packets_per_sec = total_packets / (duration + 0.001)
        bytes_per_sec = total_bytes / (duration + 0.001)
        packet_ratio = fwd_packets / (bwd_packets + 1)
        byte_ratio = fwd_bytes / (bwd_bytes + 1)
        
        # Network features
        src_ip = f"192.168.{random.randint(1, 10)}.{random.randint(1, 254)}"
        dst_ip = f"192.168.{random.randint(1, 10)}.{random.randint(1, 254)}"
        src_port = random.randint(1024, 65535)
        dst_port = random.choice([80, 443, 8080, 1883, 8883])  # Common ports
        protocol = random.choice(protocols)
        device_type = random.choice(device_types)
        
        # Timestamp
        timestamp = datetime.now() - timedelta(seconds=random.randint(0, 86400))
        
        # Compile features
        sample = {
            # Basic flow features
            'timestamp': timestamp,
            'src_ip': src_ip,
            'dst_ip': dst_ip,
            'src_port': src_port,
            'dst_port': dst_port,
            'protocol': protocol,
            'device_type': device_type,
            
            # Flow duration and packet counts
            'flow_duration': duration,
            'total_fwd_packets': fwd_packets,
            'total_bwd_packets': bwd_packets,
            'total_packets': total_packets,
            
            # Byte counts
            'total_fwd_bytes': fwd_bytes,
            'total_bwd_bytes': bwd_bytes,
            'total_bytes': total_bytes,
            
            # Packet length statistics
            'packet_length_mean': packet_length_mean,
            'packet_length_std': packet_length_std,
            'packet_length_min': max(40, packet_length_mean - 2 * packet_length_std),
            'packet_length_max': min(1500, packet_length_mean + 2 * packet_length_std),
            
            # Inter-arrival time statistics
            'flow_iat_mean': flow_iat_mean,
            'flow_iat_std': flow_iat_std,
            'flow_iat_min': max(0, flow_iat_mean - flow_iat_std),
            'flow_iat_max': flow_iat_mean + 2 * flow_iat_std,
            
            # Activity timing
            'active_time': active_time,
            'idle_time': idle_time,
            'active_ratio': active_time / (duration + 0.001),
            
            # Rate features
            'packets_per_sec': packets_per_sec,
            'bytes_per_sec': bytes_per_sec,
            'packet_ratio': packet_ratio,
            'byte_ratio': byte_ratio,
            
            # TCP flags (if TCP)
            'fin_flag_count': random.randint(0, 2) if protocol == 'TCP' else 0,
            'syn_flag_count': random.randint(0, 3) if protocol == 'TCP' else 0,
            'rst_flag_count': random.randint(0, 2) if protocol == 'TCP' else 0,
            'psh_flag_count': random.randint(0, 5) if protocol == 'TCP' else 0,
            'ack_flag_count': random.randint(0, total_packets) if protocol == 'TCP' else 0,
            
            # Additional derived features
            'avg_packet_size': total_bytes / (total_packets + 1),
            'fwd_avg_bytes_per_bulk': fwd_bytes / (fwd_packets + 1),
            'bwd_avg_bytes_per_bulk': bwd_bytes / (bwd_packets + 1),
            
            # Label
            'label': label
        }
        
        data.append(sample)
        
        # Progress indicator
        if (i + 1) % 10000 == 0:
            print(f"Generated {i + 1}/{num_samples} samples...")
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Save to CSV
    df.to_csv(save_path, index=False)
    print(f"\nDataset saved to: {save_path}")
    
    # Print statistics
    print("\n" + "="*60)
    print("DATASET STATISTICS")
    print("="*60)
    print(f"Total samples: {len(df)}")
    print(f"Number of features: {len(df.columns) - 1}")
    print(f"\nLabel distribution:")
    print(df['label'].value_counts())
    print(f"\nDevice type distribution:")
    print(df['device_type'].value_counts())
    print(f"\nProtocol distribution:")
    print(df['protocol'].value_counts())
    
    return df


# Generate binary classification dataset
def generate_binary_dataset(num_samples=30000):
    """
    Generate a simpler binary classification dataset (Benign vs Attack)
    """
    print("\nGenerating binary classification dataset...")
    
    df = generate_synthetic_healthcare_data(num_samples, 'synthetic_binary_iomt_data.csv')
    
    # Convert to binary labels
    df['binary_label'] = df['label'].apply(lambda x: 'Attack' if x != 'Benign' else 'Benign')
    
    print("\nBinary label distribution:")
    print(df['binary_label'].value_counts())
    
    # Save binary version
    df.to_csv('synthetic_binary_iomt_data.csv', index=False)
    
    return df


# Quick test function - FIXED
def test_generated_data(filepath='synthetic_iomt_data.csv'):
    """
    Quick validation of generated data
    """
    print("\n" + "="*60)
    print("TESTING GENERATED DATA")
    print("="*60)
    
    df = pd.read_csv(filepath)
    
    print("\nDataset shape:", df.shape)
    print("\nFirst 5 rows:")
    print(df.head())
    
    print("\nData types:")
    print(df.dtypes)
    
    print("\nMissing values:")
    print(df.isnull().sum().sum())
    
    print("\nBasic statistics for numeric features:")
    print(df.describe())
    
    # Check for any obvious issues - FIXED
    print("\nData validation:")
    print(f"- All durations positive: {(df['flow_duration'] >= 0).all()}")
    print(f"- All packet counts non-negative: {(df['total_packets'] >= 0).all()}")
    print(f"- All byte counts non-negative: {(df['total_bytes'] >= 0).all()}")
    
    # FIX: Extract regex pattern outside f-string
    ip_pattern = r'^\d+\.\d+\.\d+\.\d+$'
    ip_valid = df['src_ip'].str.match(ip_pattern).all()
    print(f"- Valid IP addresses: {ip_valid}")
    
    print("\n✓ Data generation successful!")


if __name__ == "__main__":
    print("="*60)
    print("SYNTHETIC HEALTHCARE NETWORK DATA GENERATOR")
    print("="*60)
    
    # Generate multi-class dataset
    print("\n[1] Generating multi-class dataset...")
    df_multiclass = generate_synthetic_healthcare_data(
        num_samples=50000, 
        save_path='synthetic_iomt_multiclass.csv'
    )
    
    # Generate binary dataset
    print("\n[2] Generating binary classification dataset...")
    df_binary = generate_binary_dataset(num_samples=30000)
    
    # Test the generated data
    print("\n[3] Validating generated data...")
    test_generated_data('synthetic_iomt_multiclass.csv')
    
    print("\n" + "="*60)
    print("ALL DATASETS GENERATED SUCCESSFULLY!")
    print("="*60)
    print("\nGenerated files:")
    print("1. synthetic_iomt_multiclass.csv (50,000 samples, 8 classes)")
    print("2. synthetic_binary_iomt_data.csv (30,000 samples, binary)")
    print("\nYou can now use these files with the main ML pipeline!")
    print("\nUsage:")
    print("  df = pd.read_csv('synthetic_iomt_multiclass.csv')")
    print("="*60)