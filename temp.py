import numpy as np

aod = np.load("data/aod_2020.npy")
print("AOD shape:", aod.shape)
print("AOD min:", np.nanmin(aod))
print("AOD max:", np.nanmax(aod))
print("AOD sample:", aod[0, :5, :5])

pred = np.load("data/predicted_aod.npy")
print("Pred shape:", pred.shape)
print("Pred min:", np.nanmin(pred))
print("Pred max:", np.nanmax(pred))
print("Pred example:", pred[0, :5, :5])