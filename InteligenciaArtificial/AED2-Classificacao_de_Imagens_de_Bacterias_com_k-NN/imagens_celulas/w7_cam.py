#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Feb 15 16:16:49 2025
 
pip install -U torch_snippets
wget -q ftp://lhcftp.nlm.nih.gov/Open-Access-Datasets/
Malaria/cell_images.zip
!unzip -qq cell_images.zip
!rm cell_images.zip

@author: clarimar
"""
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch_snippets import *

from tqdm import tqdm

id2int = {'Parasitized': 0, 'Uninfected': 1}
from torchvision import transforms as T
trn_tfms = T.Compose([
           T.ToPILImage(),
           T.Resize(128),
           T.CenterCrop(128),
           T.ColorJitter(brightness=(0.95,1.05),
                        contrast=(0.95,1.05),
                        saturation=(0.95,1.05),
                        hue=0.05),
           T.RandomAffine(5, translate=(0.01,0.1)),
                        T.ToTensor(),
                        T.Normalize(mean=[0.5, 0.5, 0.5],
                        std=[0.5, 0.5, 0.5]),
           ])
#Specify the transformations to be done on the validation images:
val_tfms = T.Compose([
           T.ToPILImage(),
           T.Resize(128),
           T.CenterCrop(128),
           T.ToTensor(),
           T.Normalize(mean=[0.5, 0.5, 0.5],
                     std=[0.5, 0.5, 0.5]),
         ])

def __init__(self, files, transform=None):
   self.files = files
   self.transform = transform
   logger.info(len(self))
def __len__(self):
   return len(self.files)
def __getitem__(self, ix):
   fpath = self.files[ix]
   clss = fname(parent(fpath))
   img = read(fpath, 1)
   return img, clss
def choose(self):
    return self[randint(len(self))]
def collate_fn(self, batch):
    _imgs, classes = list(zip(*batch))
    if self.transform:
       imgs = [self.transform(img)[None] 
               for img in _imgs]
    classes = [torch.tensor([id2int[classes]])    
               for classes in classes]
    imgs, classes = [torch.cat(i).to(device) 
                     for i in [imgs, classes]]
    return imgs, classes, _imgs

class MalariaImages:
    def __init__(self, files, transform=None):
        self.files = files
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, ix):
        fpath = self.files[ix]
        clss = fname(parent(fpath))  # Certifique-se de que `fname` e `parent` estão definidos
        img = read(fpath, 1)  # Certifique-se de que `read` está definido corretamente
        return img, clss

    def choose(self):
        return self[randint(len(self))]

    def collate_fn(self, batch):
        _imgs, classes = list(zip(*batch))
        if self.transform:
            imgs = [self.transform(img)[None] for img in _imgs]
        classes = [torch.tensor([id2int[clss]]) for clss in classes]
        imgs, classes = [torch.cat(i).to(device) for i in [imgs, classes]]
        return imgs, classes, _imgs

device = 'cuda' if torch.cuda.is_available() else 'cpu'
all_files = Glob('cell_images/*/*.png')
np.random.seed(10)
np.random.shuffle(all_files)
from sklearn.model_selection import train_test_split
trn_files, val_files = train_test_split(all_files, \
random_state=1)
from torch.utils.data import DataLoader
   
trn_ds = MalariaImages(trn_files, transform=trn_tfms)
val_ds = MalariaImages(val_files, transform=val_tfms)
trn_dl = DataLoader(trn_ds, 32, shuffle=True,
                    collate_fn=trn_ds.collate_fn)
val_dl = DataLoader(val_ds, 32, shuffle=False,
                    collate_fn=val_ds.collate_fn)
def convBlock(ni, no):
    return nn.Sequential(
           nn.Dropout(0.2),
           nn.Conv2d(ni, no, kernel_size=3, padding=1),
           nn.ReLU(inplace=True),
           nn.BatchNorm2d(no),
           nn.MaxPool2d(2),
    )

class MalariaClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            convBlock(3, 64),
            convBlock(64, 64),
            convBlock(64, 128),
            convBlock(128, 256),
            convBlock(256, 512),
            convBlock(512, 64),
            nn.Flatten(),
            nn.Linear(256, 256),
            nn.Dropout(0.2),
            nn.ReLU(inplace=True),
            nn.Linear(256, 2)  # Corrigindo para 2 classes ('Parasitized' e 'Uninfected')
        )
        self.loss_fn = nn.CrossEntropyLoss()  # Agora corretamente dentro de __init__
    
    def forward(self, x):
        return self.model(x)
    def compute_metrics(self, preds, targets):
        loss = self.loss_fn(preds, targets)
        acc = (torch.max(preds, 1)[1] == targets).float().mean()
        # Printando os valores de loss e acc
       # print(f"Loss: {loss.item():.4f}, Accuracy: {acc.item():.4f}")
        return loss, acc
    
def train_batch(model, data, optimizer, criterion):
    model.train()
    ims, labels, _ = data
    _preds = model(ims)
    optimizer.zero_grad()
    loss, acc = criterion(_preds, labels)
    loss.backward()
    optimizer.step()
    return loss.item(), acc.item()

@torch.no_grad()
def validate_batch(model, data, criterion):
    model.eval()
    ims, labels, _ = data
    _preds = model(ims)
    loss, acc = criterion(_preds, labels)
    return loss.item(), acc.item()

model = MalariaClassifier().to(device)
criterion = model.compute_metrics
optimizer = optim.Adam(model.parameters(), lr=1e-3)
n_epochs = 2
# Criando modelo e enviando para GPU/CPU
model = MalariaClassifier().to(device)
criterion = model.compute_metrics
optimizer = optim.Adam(model.parameters(), lr=1e-3)
n_epochs = 2
# Criando um dicionário para armazenar os logs
#log = {"epoch": [], "trn_loss": [], "trn_acc": [], "val_loss": [], "val_acc": []}
#log = Report(n_epochs)
'''
# Loop de treinamento
for ex in range(n_epochs):
    N = len(trn_dl)
    
    for bx, data in enumerate(trn_dl):
        loss, acc = train_batch(model, data, optimizer, criterion)
        
        # Registrando no dicionário manualmente
        log["epoch"].append(ex + (bx + 1) / N)
        log["trn_loss"].append(loss)
        log["trn_acc"].append(acc)

        #print(f"Training - Epoch {ex+1} [{bx+1}/{N}]: Loss={loss:.4f}, Acc={acc:.4f}", end='\r')

    N = len(val_dl)

    for bx, data in enumerate(val_dl):
        loss, acc = validate_batch(model, data, criterion)

        # Registrando no dicionário manualmente
        log["val_loss"].append(loss)
        log["val_acc"].append(acc)

        #print(f"Validation - Epoch {ex+1} [{bx+1}/{N}]: Loss={loss:.4f}, Acc={acc:.4f}", end='\r')

    # Reportando médias ao final de cada época
    avg_trn_loss = sum(log["trn_loss"][-N:]) / N
    avg_trn_acc = sum(log["trn_acc"][-N:]) / N
    avg_val_loss = sum(log["val_loss"][-N:]) / N
    avg_val_acc = sum(log["val_acc"][-N:]) / N
    #print(f"\nEpoch {ex+1} Completed - Train Loss: {avg_trn_loss:.4f}, Train Acc: {avg_trn_acc:.4f}, "
    #     f"Val Loss: {avg_val_loss:.4f}, Val Acc: {avg_val_acc:.4f}")

for ex in range(n_epochs):
    N = len(trn_dl)
    for bx, data in enumerate(trn_dl):
        loss, acc = train_batch(model, data, optimizer, \
                                    criterion)
        log.record(ex+(bx+1)/N,trn_loss=loss,trn_acc=acc, \
                                    end='\r')
    N = len(val_dl)
    for bx, data in enumerate(val_dl):
        loss, acc = validate_batch(model, data, criterion)
        log.record(ex+(bx+1)/N,val_loss=loss,val_acc=acc, \
                                      end='\r')
        log.report_avgs(ex+1)
'''

n_epochs = 2  # Ajuste conforme necessário
log = {"epoch": [], "trn_loss": [], "trn_acc": [], "val_loss": [], "val_acc": []}

for ex in range(n_epochs):
    print(f"\nEpoch {ex+1}/{n_epochs}")
    
    N = len(trn_dl)
    for bx, data in tqdm(enumerate(trn_dl), total=N, desc="Training"):
        loss, acc = train_batch(model, data, optimizer, criterion)
        log["trn_loss"].append(loss)
        log["trn_acc"].append(acc)
    
    N = len(val_dl)
    for bx, data in tqdm(enumerate(val_dl), total=N, desc="Validation"):
        loss, acc = validate_batch(model, data, criterion)
        log["val_loss"].append(loss)
        log["val_acc"].append(acc)

im2fmap = nn.Sequential(*(list(model.model[:5].children())+ \
                        list(model.model[5][:2].children())))

def im2gradCAM(x):
    model.eval()
    logits = model(x)
    heatmaps = []
    activations = im2fmap(x)
    print(activations.shape)
    pred = logits.max(-1)[-1]
    # get the model's prediction
    model.zero_grad()
    # compute gradients with respect to
    # model's most confident logit
    logits[0,pred].backward(retain_graph=True)
    # get the gradients at the required featuremap location
    # and take the avg gradient for every featuremap
    pooled_grads = model.model[-7][1]\
                        .weight.grad.data.mean((0,2,3))
    # multiply each activation map with
    # corresponding gradient average
    for i in range(activations.shape[1]):
        activations[:,i,:,:] *= pooled_grads[i]
        # take the mean of all weighted activation maps
        # (that has been weighted by avg. grad at each fmap)
        heatmap =torch.mean(activations, dim=1)[0].cpu().detach()
        return heatmap, 'Uninfected' if pred.item() \
   else 'Parasitized'

SZ = 128
def upsampleHeatmap(map, img):
    m,M = map.min(), map.max()
    map = 255 * ((map-m) / (M-m))
    map = np.uint8(map)
    map = cv2.resize(map, (SZ,SZ))
    map = cv2.applyColorMap(255-map, cv2.COLORMAP_JET)
    map = np.uint8(map)
    map = np.uint8(map*0.7 + img*0.3)
    return map
N = 20
_val_dl = DataLoader(val_ds, batch_size=N, shuffle=True, \
collate_fn=val_ds.collate_fn)
x,y,z = next(iter(_val_dl))
for i in range(N):
    image = resize(z[i], SZ)
    heatmap, pred = im2gradCAM(x[i:i+1])
    if(pred=='Uninfected'):
      continue
    heatmap = upsampleHeatmap(heatmap, image)
    subplots([image, heatmap], nc=2, figsize=(5,3), \
    suptitle=pred)