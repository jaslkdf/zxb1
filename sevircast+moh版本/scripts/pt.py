import torch

checkpoint = torch.load("/gpfs/home/E23301254/sevircast/sevirmodels_6frame/epoch=218-val_loss_ema=0.0328.ckpt", map_location="cpu")

model_state_dict = checkpoint["state_dict"]


torch.save(model_state_dict, "/gpfs/home/E23301254/sevircast/sevirmodels_6frame/epoch.pt")
