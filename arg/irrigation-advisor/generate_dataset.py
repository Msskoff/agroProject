import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

np.random.seed(42)
random.seed(42)


def generate_irrigation_dataset(num_days=90, samples_per_day=24):
    print("="*70)
    print("GENERATING SYNTHETIC IRRIGATION DATASET")
    print("="*70)
    
    total_samples = num_days * samples_per_day
    
    # Generate timestamps (hourly data)
    start_date = datetime(2024, 6, 1, 0, 0, 0)
    timestamps = [start_date + timedelta(hours=i) for i in range(total_samples)]
    
    # Initialize arrays
    soil_moisture = np.zeros(total_samples)
    temperature = np.zeros(total_samples)
    humidity = np.zeros(total_samples)
    irrigate = np.zeros(total_samples, dtype=int)
    irrigation_volume = np.zeros(total_samples)
    
    # Initial conditions
    current_moisture = 75.0  # Start at 75%
    
    # Irrigation parameters
    moisture_threshold_low = 65.0  # Start irrigation below this
    moisture_threshold_high = 80.0  # Stop irrigation above this
    base_irrigation_volume = 50.0  # Base liters per hour
    
    print(f"\nGenerating {total_samples} samples over {num_days} days...")
    print(f"Irrigation thresholds: {moisture_threshold_low}% - {moisture_threshold_high}%")
    
    for i in range(total_samples):
        hour = timestamps[i].hour
        day_of_year = timestamps[i].timetuple().tm_yday
        
        # ============================================================================
        # REALISTIC EXAMPLE #1: Temperature follows natural daily & seasonal patterns
        # ============================================================================
        # At 2 AM: ~18°C (cool night)
        # At 2 PM: ~35°C (hot afternoon) 
        # Winter day: -5°C adjustment, Summer day: +5°C adjustment
        # Random noise: ±2°C (weather variability)
        temp_daily_cycle = 10 * np.sin((hour - 6) * np.pi / 12)  # Peak at 2 PM
        temp_seasonal = 5 * np.sin((day_of_year - 172) * 2 * np.pi / 365)  # Peak mid-summer
        temp_base = 25
        temp_noise = np.random.normal(0, 2)
        temperature[i] = temp_base + temp_daily_cycle + temp_seasonal + temp_noise
        temperature[i] = np.clip(temperature[i], 15, 40)
        
        # ============================================================================
        # REALISTIC EXAMPLE #2: Humidity inversely correlates with temperature
        # ============================================================================
        # When temp=35°C (hot): humidity drops to ~52% (dry air)
        # When temp=20°C (cool): humidity rises to ~64% (moist air)
        # Plus ±5% random noise (microclimates, wind)
        humidity_base = 60
        humidity_temp_effect = -0.8 * (temperature[i] - 25)
        humidity_noise = np.random.normal(0, 5)
        humidity[i] = humidity_base + humidity_temp_effect + humidity_noise
        humidity[i] = np.clip(humidity[i], 30, 90)
        
        # ============================================================================
        # REALISTIC EXAMPLE #3: Moisture loss varies by weather & time
        # ============================================================================
        # Night (3 AM, 20°C, 65% humidity): -0.13% moisture/hour (slow evaporation)
        # Day (2 PM, 35°C, 50% humidity): -0.68% moisture/hour (rapid evaporation)
        # Random events: ±0.1% (sudden rain shower, cloud cover)
        evaporation_rate = 0.3  # Base rate per hour
        temp_factor = 1 + 0.03 * (temperature[i] - 25)  # More evaporation when hot
        humidity_factor = 1 - 0.01 * (humidity[i] - 60)  # Less evaporation when humid
        
        # Daytime has more evaporation (solar radiation, wind)
        time_factor = 1.5 if 8 <= hour <= 18 else 0.5
        
        moisture_decline = evaporation_rate * temp_factor * humidity_factor * time_factor
        
        # Add random variation (rain, clouds, etc.)
        moisture_decline += np.random.normal(0, 0.1)
        
        # Apply moisture decline
        current_moisture -= moisture_decline
        
        # ============================================================================
        # REALISTIC EXAMPLE #4: Human decision-making is NOISY and context-dependent
        # ============================================================================
        # Unlike a perfect algorithm, farmers consider multiple uncertain factors:
        # - Moisture sensor might read 64%, but threshold varies 62-68% day-to-day
        # - Prefer morning/evening irrigation, but not strictly enforced
        # - Weather forecast affects decisions (might delay if rain expected)
        # - 5% chance of manual override (forgot, emergency, equipment test)
        should_irrigate = False
        
        # Factor 1: Moisture threshold (varies day to day)
        daily_threshold_variation = np.random.normal(0, 3)
        effective_threshold_low = moisture_threshold_low + daily_threshold_variation
        
        # Factor 2: Time preferences (but not perfect)
        is_good_time = (5 <= hour <= 9) or (17 <= hour <= 21)
        
        # Factor 3: Weather considerations (simulated)
        weather_factor = np.random.random()  # Simulates unpredictable weather
        
        # Factor 4: Manual overrides (humans don't always follow rules)
        manual_override_chance = np.random.random()
        
        # ============================================================================
        # REALISTIC EXAMPLE #5: Probabilistic decisions (same input ≠ same output)
        # ============================================================================
        # Moisture=63%, 3 PM, 28°C, clear sky → 80% likely irrigate
        # Moisture=63%, 3 AM, 28°C, clear sky → 60% likely irrigate (bad timing)
        # Moisture=63%, 8 AM, 28°C, rain forecast → 24% likely irrigate (delayed)
        # Moisture=63%, 2 PM, 35°C, clear sky → 90% likely irrigate (hot + urgent)
        if current_moisture < effective_threshold_low:
            # Base probability
            prob_irrigate = 0.7
            
            # Adjust for time of day
            if is_good_time:
                prob_irrigate += 0.2
            else:
                prob_irrigate -= 0.1
            
            # Adjust for how low moisture is
            moisture_urgency = max(0, (effective_threshold_low - current_moisture) / 10)
            prob_irrigate += moisture_urgency * 0.15
            
            # Weather consideration (might delay if rain expected)
            if weather_factor < 0.15:  # 15% chance of "expecting rain"
                prob_irrigate *= 0.3
            
            # Temperature factor (more urgent when hot)
            if temperature[i] > 32:
                prob_irrigate += 0.1
            
            # Manual override (5% chance of random decision)
            if manual_override_chance < 0.05:
                prob_irrigate = np.random.random()
            
            prob_irrigate = np.clip(prob_irrigate, 0, 1)
            should_irrigate = np.random.random() < prob_irrigate
        
        # ============================================================================
        # REALISTIC EXAMPLE #6: Preventive irrigation & human errors
        # ============================================================================
        # Moisture=67% (above 65% threshold) at 7 AM → 15% chance preventive irrigation
        # Moisture=82% (too wet!) → 95% chance skip, but 5% chance error (valve stuck)
        elif effective_threshold_low <= current_moisture < moisture_threshold_low + 5:
            if is_good_time and np.random.random() < 0.15:  # 15% preventive irrigation
                should_irrigate = True
        
        # Don't over-irrigate (but not perfect)
        if current_moisture > moisture_threshold_high:
            should_irrigate = False if np.random.random() < 0.95 else True  # 5% error rate
        
        # ============================================================================
        # REALISTIC EXAMPLE #7: Irrigation volume is highly variable & imperfect
        # ============================================================================
        # Same conditions can yield different volumes:
        # - Deficit=15%, 25°C, 60% humidity → 45-75 liters (operator judgment)
        # - Deficit=15%, 35°C, 40% humidity → 65-95 liters (hot & dry)
        # - Applied 80L but only 56-72L effective (70-90% efficiency: runoff, wind)
        if should_irrigate:
            irrigate[i] = 1
            
            # Volume has high variability based on multiple factors
            moisture_deficit = max(1, moisture_threshold_high - current_moisture)
            
            # Base volume varies significantly
            base_vol = np.random.uniform(30, 70)  # High variance in base
            
            # Adjust for moisture deficit (but not perfectly)
            deficit_factor = (moisture_deficit / 15) * np.random.uniform(0.8, 1.2)
            
            # Temperature adjustment (more water when hot, but noisy)
            temp_adjustment = 1 + 0.02 * (temperature[i] - 25) * np.random.uniform(0.7, 1.3)
            
            # Humidity affects evaporation (inverse relationship)
            humidity_factor = 1 + 0.01 * (60 - humidity[i]) * np.random.uniform(0.5, 1.5)
            
            # Operator variability (humans don't calculate perfectly)
            operator_error = np.random.uniform(0.7, 1.4)
            
            volume = base_vol * deficit_factor * temp_adjustment * humidity_factor * operator_error
            
            # Add random noise
            volume += np.random.normal(0, 8)
            
            # Equipment constraints (flow rate limits)
            volume = np.clip(volume, 15, 120)
            
            irrigation_volume[i] = volume
            
            # Moisture increase from irrigation (with efficiency loss)
            efficiency = np.random.uniform(0.7, 0.9)  # 70-90% efficient
            moisture_increase = (volume / base_irrigation_volume) * 2.5 * efficiency
            current_moisture += moisture_increase
        
        # ============================================================================
        # REALISTIC EXAMPLE #8: Sensor noise & spatial variability
        # ============================================================================
        # True moisture might be 72.0%, but sensor reads 71.7% or 72.4%
        # Field has micro-variations (one spot 71%, another 73%)
        current_moisture += np.random.normal(0, 0.3)
        
        # Ensure moisture stays in valid range
        current_moisture = np.clip(current_moisture, 40, 95)
        
        soil_moisture[i] = current_moisture
    
    # Create DataFrame
    df = pd.DataFrame({
        'timestamp': timestamps,
        'soil_moisture': np.round(soil_moisture, 2),
        'temperature': np.round(temperature, 2),
        'humidity': np.round(humidity, 2),
        'irrigate': irrigate,
        'irrigation_volume': np.round(irrigation_volume, 2)
    })
    
    # Statistics
    irrigation_events = df[df['irrigate'] == 1]
    total_volume = irrigation_events['irrigation_volume'].sum()
    
    print(f"\n✓ Dataset generated successfully!")
    print(f"\nDataset Statistics:")
    print(f"  Total samples: {len(df):,}")
    print(f"  Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    print(f"  Duration: {num_days} days")
    print(f"\nIrrigation Statistics:")
    print(f"  Irrigation events: {len(irrigation_events):,} ({len(irrigation_events)/len(df)*100:.2f}%)")
    print(f"  Total water used: {total_volume:,.2f} liters")
    print(f"  Avg volume per event: {irrigation_events['irrigation_volume'].mean():.2f} liters")
    print(f"\nSoil Moisture:")
    print(f"  Mean: {df['soil_moisture'].mean():.2f}%")
    print(f"  Range: {df['soil_moisture'].min():.2f}% - {df['soil_moisture'].max():.2f}%")
    print(f"\nTemperature:")
    print(f"  Mean: {df['temperature'].mean():.2f}°C")
    print(f"  Range: {df['temperature'].min():.2f}°C - {df['temperature'].max():.2f}°C")
    print(f"\nHumidity:")
    print(f"  Mean: {df['humidity'].mean():.2f}%")
    print(f"  Range: {df['humidity'].min():.2f}% - {df['humidity'].max():.2f}%")
    
    return df


def save_dataset(df, filename='synthetic_irrigation_data.csv'):
    """Save dataset to CSV file."""
    df.to_csv(filename, index=False)
    print(f"\n✓ Dataset saved to: {filename}")
    print(f"  File size: {len(df)} rows × {len(df.columns)} columns")


def main():
    """Generate the synthetic irrigation dataset."""
    
    # Generate 90 days of hourly data
    df = generate_irrigation_dataset(num_days=90, samples_per_day=24)
    
    # Save to CSV
    save_dataset(df, 'synthetic_irrigation_data.csv')
    
    # Display sample
    print("\n" + "="*70)
    print("SAMPLE DATA (First 10 rows)")
    print("="*70)
    print(df.head(10).to_string(index=False))
    
    print("\n" + "="*70)
    print("SAMPLE IRRIGATION EVENTS")
    print("="*70)
    irrigation_samples = df[df['irrigate'] == 1].head(10)
    print(irrigation_samples.to_string(index=False))
    
    print("\n" + "="*70)
    print("Dataset generation complete!")
    print("="*70)
    
    return df


if __name__ == "__main__":
    df = main()
