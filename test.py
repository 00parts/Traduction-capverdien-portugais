import numpy as np

x = np.load("/home/maiwenn/Documents/M2 IM/Réseaux de neurones/Traduction-capverdien-portugais/train/decoder_target.npy", allow_pickle=True)
print(type(x))
print(x.dtype)
print(x[0]) 
