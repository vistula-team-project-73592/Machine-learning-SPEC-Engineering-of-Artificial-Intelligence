import os
import torch
import torch.nn as nn
import torch.optim as optim
from codecarbon import OfflineEmissionsTracker
from models import BigCNN, get_dataloaders

def track_training():
    print("--- Tracking Training Emissions ---")
    tracker = OfflineEmissionsTracker(country_iso_code="AZE", output_dir=".")
    tracker.start()
    
    trainloader, _ = get_dataloaders(batch_size=128)
    model = BigCNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    model.train()
    for epoch in range(2):
        for images, labels in trainloader:
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            
    emissions = tracker.stop()
    print(f"Training Emissions:  {emissions * 1000:.6f} g CO2eq")

def track_inference():
    print("\n--- Tracking Inference Emissions (10,000 samples) ---")
    tracker = OfflineEmissionsTracker(country_iso_code="AZE", output_dir=".")
    tracker.start()
    
    model = BigCNN()
    if os.path.exists("baseline.pth"):
        model.load_state_dict(torch.load("baseline.pth"))
    model.eval()

    dummy_input = torch.randn(1, 1, 28, 28)
    with torch.no_grad():
        for _ in range(10000):
            _ = model(dummy_input)
            
    emissions = tracker.stop()
    print(f"Inference Emissions: {emissions * 1000:.6f} g CO2eq")

def main():
    track_training()
    track_inference()

if __name__ == "__main__":
    main()