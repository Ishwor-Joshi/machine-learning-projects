#SIE 598 Project 2 — reproducible experiment implementation.
from pathlib import Path
import zipfile
import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.decomposition import PCA
from sklearn.metrics import (classification_report, ConfusionMatrixDisplay, accuracy_score,
                             mean_squared_error, mean_absolute_error, r2_score)

# Locate the dataset and output folder relative to this script, not the working directory.
ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'P2_datasets'
OUT = ROOT / 'project2_results'
OUT.mkdir(exist_ok=True)
# Fix random seeds so the split, initialization and batch order are repeatable.
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(2)
# Extract the supplied archive only when the dataset folder is missing.
if not DATA.exists():
    archive = next((p for p in [ROOT/'P2_datasets.zip', ROOT/'P2_datasets(2).zip'] if p.exists()), None)
    if archive is None:
        raise FileNotFoundError('Place the dataset ZIP beside this script.')
    with zipfile.ZipFile(archive) as z:
        z.extractall(ROOT)

# Set this to False if only saved PNG files are needed.
SHOW_PLOTS = True

# Save each figure and keep it open for viewing at the end of the program.
def save(name):
    plt.tight_layout()
    plt.savefig(OUT / (name + '.png'), dpi=300)
    if not SHOW_PLOTS:
        plt.close()

# Part 1: exploration and image/record alignment.
# Use image_id as a unique index to align numerical records and image files.
df = pd.read_csv(DATA/'environmental_data.csv').set_index('image_id')
assert df.index.is_unique
# Select the five environmental predictors; temperature is the regression target.
features = ['vegetation_index','impervious_surface_fraction','building_density','elevation_m','population_density_per_km2']
target = 'land_surface_temperature_c'
# Use a consistent alphabetical class order for labels and the confusion matrix.
classes = sorted(df.image_class.unique())
# Check the expected number of classes and ensure numerical inputs are complete.
assert len(classes) == 3 and not df[features+[target]].isna().any().any()
print('Records:', len(df), '\nClass counts:\n', df.image_class.value_counts())
print('Descriptive statistics:\n', df[features+[target]].describe())
df[features+[target]].describe().to_csv(OUT/'descriptive_statistics.csv')
# Load RGB images, resize to a common shape and normalize pixel values to [0, 1].
images = {}
for image_id, row in df.iterrows():
    with Image.open(DATA/'satellite_images'/row.image_class/(str(image_id)+'.png')) as im:
        images[image_id] = np.asarray(im.convert('RGB').resize((64,64)), dtype=np.float32)/255
# Display three reproducibly sampled examples from each image category.
fig, axes = plt.subplots(3,3,figsize=(8,8))
for i, c in enumerate(classes):
    for j, image_id in enumerate(df[df.image_class==c].sample(3,random_state=SEED).index):
        axes[i,j].imshow(images[image_id]); axes[i,j].set_title(str(image_id)); axes[i,j].axis('off')
save('01_image_examples')
# Examine the relationship between each numerical predictor and temperature.
fig, axes = plt.subplots(2,3,figsize=(12,7))
for ax, f in zip(axes.flat, features):
    ax.scatter(df[f],df[target],s=10,alpha=.6); ax.set_xlabel(f); ax.set_ylabel('Temperature (C)')
axes.flat[-1].axis('off'); save('02_environmental_relationships')
print('Temperature correlations:\n',df[features+[target]].corr()[target])

# Shared stratified ID split: never select models on test results.
train_ids, rest_ids = train_test_split(df.index.to_numpy(),test_size=.4,stratify=df.image_class,random_state=SEED)
# Divide the remaining 40% equally into validation and test sets, preserving class proportions.
val_ids,test_ids = train_test_split(rest_ids,test_size=.5,stratify=df.loc[rest_ids,'image_class'],random_state=SEED)
# Confirm that no image ID appears in more than one subset.
assert not (set(train_ids)&set(val_ids) or set(train_ids)&set(test_ids) or set(val_ids)&set(test_ids))
# Save the shared split so the numerical and image experiments can be checked.
for name, ids in [('train',train_ids),('validation',val_ids),('test',test_ids)]:
    print(name,len(ids),df.loc[ids,'image_class'].value_counts().to_dict())
    df.loc[ids].to_csv(OUT/f'{name}_records.csv')

# Convert images from HWC to CHW layout and encode class names as integer labels.
def image_data(ids):
    x = torch.tensor(np.stack([images[i] for i in ids])).permute(0,3,1,2)
    y = torch.tensor([classes.index(c) for c in df.loc[ids,'image_class']],dtype=torch.long)
    return TensorDataset(x,y)

# Part 2: convolutional neural network.
# Two convolution/pooling blocks learn spatial features and reduce 64x64 images to 16x16.
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        # ReLU introduces nonlinearity; the dense layers produce three class logits.
        self.net = nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Flatten(),
            nn.Linear(32*16*16,64),nn.ReLU(),nn.Linear(64,3))
    def forward(self,x): return self.net(x)

# Shared training routine. Retain the checkpoint with minimum validation loss.
# Use the same training routine for classification and regression with different loss functions.
def train(model_factory, train_data, val_data, criterion, lr, epochs, name):
    # Reset initialization and shuffle seeds for a controlled learning-rate comparison.
    torch.manual_seed(SEED)
    model = model_factory()
    optimizer = torch.optim.Adam(model.parameters(),lr=lr)
    # Shuffle training examples in mini-batches; validation examples are not used for updates.
    loader = DataLoader(train_data,batch_size=32,shuffle=True,generator=torch.Generator().manual_seed(SEED))
    vx,vy = val_data.tensors
    # Track the lowest validation loss and retain an independent copy of the weights.
    best_loss = float('inf'); best_state = None; history=[]
    for epoch in range(epochs):
        # Enable training mode and accumulate sample-weighted batch losses.
        model.train(); total=0
        for x,y in loader:
            # Clear gradients, compute the loss, backpropagate and update model weights.
            optimizer.zero_grad(); loss=criterion(model(x),y); loss.backward(); optimizer.step()
            total += loss.item()*len(x)
        # Evaluate validation loss without gradient calculation or weight updates.
        model.eval()
        with torch.no_grad(): vl=criterion(model(vx),vy).item()
        # Store mean training loss and validation loss for each epoch.
        history.append((epoch+1,total/len(train_data),vl))
        # Select checkpoints using validation loss, never test performance.
        if vl < best_loss:
            best_loss=vl; best_state=copy.deepcopy(model.state_dict()); best_epoch=epoch+1
    # Restore the best checkpoint rather than automatically using the final epoch.
    model.load_state_dict(best_state)
    torch.save(best_state,OUT/f'{name}.pt')
    # Save the loss history and plot convergence for later comparison.
    h=pd.DataFrame(history,columns=['epoch','training_loss','validation_loss'])
    h.to_csv(OUT/f'{name}_history.csv',index=False)
    plt.figure(); plt.plot(h.epoch,h.training_loss,label='Training'); plt.plot(h.epoch,h.validation_loss,label='Validation')
    plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.title(name); plt.legend(); save(name+'_loss')
    print(name,'best validation loss',best_loss,'epoch',best_epoch)
    return model, {'experiment':name,'learning_rate':lr,'best_validation_loss':best_loss,'best_epoch':best_epoch}

# Change learning rate while keeping other settings fixed.
cnn_runs=[train(CNN,image_data(train_ids),image_data(val_ids),nn.CrossEntropyLoss(),lr,30,f'cnn_{i}') for i,lr in enumerate([.001,.0005],1)]
pd.DataFrame([r[1] for r in cnn_runs]).to_csv(OUT/'cnn_experiments.csv',index=False)
# Select the CNN with the lowest validation loss before evaluating the held-out test set.
cnn, info=min(cnn_runs,key=lambda r:r[1]['best_validation_loss'])
print('Selected CNN:',info)
x,y=image_data(test_ids).tensors
# Choose the class with the largest output logit for each test image.
with torch.no_grad(): pred=cnn(x).argmax(1).numpy()
print('CNN test accuracy:',accuracy_score(y,pred))
# Calculate per-class precision, recall and F1, including aggregate scores.
report=classification_report(y,pred,labels=range(3),target_names=classes,zero_division=0,output_dict=True)
pd.DataFrame(report).T.to_csv(OUT/'cnn_test_metrics.csv')
print(pd.DataFrame(report).T)
ConfusionMatrixDisplay.from_predictions(y,pred,labels=range(3),display_labels=classes,cmap='Blues'); save('03_confusion_matrix')

# Part 3: numerical regression; fit preprocessing on training data only.
# Learn scaling parameters from training inputs only to prevent data leakage.
scaler=StandardScaler().fit(df.loc[train_ids,features])
# Apply the same fitted scaler to each subset and keep targets in degrees Celsius.
def numeric_data(ids):
    x=torch.tensor(scaler.transform(df.loc[ids,features]),dtype=torch.float32)
    y=torch.tensor(df.loc[ids,target].to_numpy(),dtype=torch.float32).reshape(-1,1)
    return TensorDataset(x,y)
# Map five inputs through two nonlinear hidden layers to one continuous temperature output.
class FFNN(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(5,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))
    def forward(self,x): return self.net(x)
# Compare two learning rates using mean squared error as the regression loss.
reg_runs=[train(FFNN,numeric_data(train_ids),numeric_data(val_ids),nn.MSELoss(),lr,200,f'ffnn_{i}') for i,lr in enumerate([.001,.005],1)]
pd.DataFrame([r[1] for r in reg_runs]).to_csv(OUT/'ffnn_experiments.csv',index=False)
# Choose the regression checkpoint using validation loss before final testing.
reg,info=min(reg_runs,key=lambda r:r[1]['best_validation_loss']); print('Selected FFNN:',info)
x,y=numeric_data(test_ids).tensors
actual=y.numpy().ravel()
with torch.no_grad(): predicted=reg(x).numpy().ravel()
# Fit a simpler baseline using the same predictors and training/test IDs.
linear=LinearRegression().fit(scaler.transform(df.loc[train_ids,features]),df.loc[train_ids,target])
baseline=linear.predict(scaler.transform(df.loc[test_ids,features]))
# MSE measures squared error, RMSE and MAE are in degrees Celsius, and R2 measures fit.
def metrics(name,p):
    mse=mean_squared_error(actual,p)
    return {'model':name,'MSE':mse,'RMSE':np.sqrt(mse),'MAE':mean_absolute_error(actual,p),'R2':r2_score(actual,p)}
# Compare both models on the same held-out observations.
results=pd.DataFrame([metrics('FFNN',predicted),metrics('Linear Regression',baseline)])
print(results); results.to_csv(OUT/'regression_test_metrics.csv',index=False)
# Save individual predictions for investigating large residuals.
pd.DataFrame({'image_id':test_ids,'actual':actual,'FFNN':predicted,'linear':baseline}).to_csv(OUT/'temperature_predictions.csv',index=False)
# Compare predictions with the ideal diagonal: points farther away have larger errors.
plt.figure(); plt.scatter(actual,predicted,label='FFNN'); plt.scatter(actual,baseline,marker='x',label='Linear Regression'); lo=min(actual.min(),predicted.min(),baseline.min()); hi=max(actual.max(),predicted.max(),baseline.max()); plt.plot([lo,hi],[lo,hi],'k--'); plt.xlabel('Actual temperature (C)'); plt.ylabel('Predicted temperature (C)'); plt.legend(); save('04_temperature_predictions')

# Part 4: paired category/environment summaries and potential exceptions.
# Group paired environmental records by their known image category.
cols=[target,'vegetation_index','impervious_surface_fraction','building_density']
# Calculate category averages to compare environmental patterns.
summary=df.groupby('image_class')[cols].mean(); print(summary); summary.to_csv(OUT/'category_means.csv')
summary.plot.bar(subplots=True,layout=(2,2),figsize=(10,7),legend=False,rot=0); save('05_category_comparison')
# Inspect unusually warm/cool records within each category yourself.
# Save the coolest and warmest observation in each class for examining exceptions.
exceptions=df.groupby('image_class',group_keys=False).apply(lambda g: g.sort_values(target).iloc[[0,-1]])
exceptions.to_csv(OUT/'category_temperature_extremes.csv')

# Part 5: optional PCA, fitted on standardized training inputs only.
# Fit PCA only on standardized training predictors; exclude the temperature target.
pca=PCA().fit(scaler.transform(df.loc[train_ids,features]))
# Report the variance explained by every component and the cumulative fraction.
variance=pd.DataFrame({'PC':np.arange(1,6),'explained_variance_ratio':pca.explained_variance_ratio_,'cumulative':np.cumsum(pca.explained_variance_ratio_)})
print(variance); variance.to_csv(OUT/'pca_variance.csv',index=False)
plt.figure(); plt.bar(variance.PC,variance.explained_variance_ratio); plt.xlabel('Principal component'); plt.ylabel('Explained variance ratio'); save('06_pca_variance')
# Project training inputs into principal-component space for visualization.
pcs=pca.transform(scaler.transform(df.loc[train_ids,features]))
plt.figure()
# Color the first two principal components by known image category.
for c in classes:
    mask=df.loc[train_ids,'image_class'].to_numpy()==c
    plt.scatter(pcs[mask,0],pcs[mask,1],label=c,alpha=.7)
plt.xlabel('PC1'); plt.ylabel('PC2'); plt.legend(); save('07_pca_projection')
print('Results saved in',OUT)

# Display all figures after the calculations are completed.
if SHOW_PLOTS:
    plt.show()
