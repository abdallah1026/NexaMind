# app/ml/training/train_anomaly_detector.py
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent.parent.parent))

from app.services.anomaly_service import AnomalyDetectionService
from app.ml.anomaly.ensemble.anomaly_ensemble import EnsembleAnomalyDetector
from datetime import datetime

def generate_sample_transactions(n_normal: int = 1000, n_anomalies: int = 50) -> pd.DataFrame:
    """Generate sample transaction data with some anomalies"""
    np.random.seed(42)
    
    transactions = []
    
    # Generate normal transactions
    for i in range(n_normal):
        date = pd.Timestamp('2024-01-01') + pd.Timedelta(days=np.random.randint(0, 90))
        hour = np.random.randint(9, 17)
        amount = np.random.normal(1000, 200)
        vendor = np.random.choice(['Vendor A', 'Vendor B', 'Vendor C', 'Vendor D'])
        
        transactions.append({
            'transaction_id': f'normal_{i}',
            'date': date,
            'hour': hour,
            'amount': max(10, amount),
            'vendor': vendor,
            'description': f'Payment to {vendor}',
            'is_anomaly': 0
        })
    
    # Generate anomalies
    for i in range(n_anomalies):
        date = pd.Timestamp('2024-01-01') + pd.Timedelta(days=np.random.randint(0, 90))
        
        # Different types of anomalies
        anomaly_type = np.random.choice(['amount', 'timing', 'duplicate', 'vendor'])
        
        if anomaly_type == 'amount':
            # Unusually large amount
            amount = np.random.normal(10000, 2000)
            hour = np.random.randint(9, 17)
            vendor = np.random.choice(['Vendor A', 'Vendor B'])
        elif anomaly_type == 'timing':
            # After hours or weekend
            amount = np.random.normal(1000, 200)
            hour = np.random.choice([2, 3, 22, 23])  # Late night
            vendor = np.random.choice(['Vendor A', 'Vendor B'])
        elif anomaly_type == 'duplicate':
            # Duplicate of a normal transaction
            amount = 1000
            hour = 10
            vendor = 'Vendor A'
        else:  # vendor anomaly
            # Unusual vendor
            amount = np.random.normal(1000, 200)
            hour = np.random.randint(9, 17)
            vendor = np.random.choice(['Vendor X', 'Vendor Y', 'Vendor Z'])
        
        transactions.append({
            'transaction_id': f'anomaly_{i}',
            'date': date,
            'hour': hour,
            'amount': amount,
            'vendor': vendor,
            'description': f'Payment to {vendor}',
            'is_anomaly': 1
        })
    
    # Shuffle
    df = pd.DataFrame(transactions)
    df = df.sample(frac=1).reset_index(drop=True)
    
    return df

def train_anomaly_detector():
    """Train anomaly detection model"""
    print("=" * 60)
    print("🔍 ANOMALY DETECTION MODEL TRAINING")
    print("=" * 60)
    
    # Generate sample data
    print("\n📊 Generating sample transaction data...")
    df = generate_sample_transactions(n_normal=2000, n_anomalies=100)
    print(f"   Generated {len(df)} transactions")
    print(f"   Anomalies: {df['is_anomaly'].sum()} ({df['is_anomaly'].mean()*100:.1f}%)")
    
    # Create service
    service = AnomalyDetectionService()
    
    # Train model
    print("\n🧠 Training ensemble model...")
    feature_cols = ['amount', 'hour']  # Simple features for demo
    train_results = service.train(
        df, 
        feature_columns=feature_cols,
        save_path="models/saved/anomaly_ensemble.joblib"
    )
    
    print(f"\n✅ Training complete!")
    print(f"   ML training: {train_results['ml_training']}")
    
    # Test detection
    print("\n🔍 Testing detection on sample data...")
    results = service.detect(
        df.head(500),
        amount_col='amount',
        vendor_col='vendor'
    )
    
    print(f"\n📊 Detection Results:")
    print(f"   Total transactions: {results['summary']['total_transactions']}")
    print(f"   Anomalies detected: {results['summary']['total_anomalies']}")
    print(f"   Anomaly rate: {results['summary']['anomaly_rate']:.2%}")
    print(f"   By level: {results['summary']['by_level']}")
    
    # Show top anomalies
    print("\n🔥 Top 5 Anomalies:")
    for i, anomaly in enumerate(results['anomalies'][:5]):
        print(f"\n   {i+1}. Transaction: {anomaly.get('transaction_id', 'Unknown')}")
        print(f"      Amount: ${anomaly['amount']:.2f}")
        print(f"      Score: {anomaly['anomaly_score']:.2f} ({anomaly['anomaly_level']})")
        print(f"      Explanation: {anomaly.get('explanation', 'No explanation')}")
    
    # Test single transaction
    print("\n🔎 Testing single transaction detection...")
    new_transaction = {
        'transaction_id': 'test_001',
        'date': pd.Timestamp('2024-04-01'),
        'hour': 3,  # 3 AM - suspicious
        'amount': 15000,  # Large - suspicious
        'vendor': 'Unknown Vendor',
        'description': 'Test transaction'
    }
    
    single_result = service.detect_single_transaction(new_transaction, df)
    print(f"\n   Is anomaly: {single_result['is_anomaly']}")
    print(f"   Level: {single_result['anomaly_level']}")
    print(f"   Score: {single_result['anomaly_score']:.2f}")
    print(f"   Explanation: {single_result['explanation']}")
    
    print("\n✅ Anomaly detector training complete!")

if __name__ == "__main__":
    train_anomaly_detector()