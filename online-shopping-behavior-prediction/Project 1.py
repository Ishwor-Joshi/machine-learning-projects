#SIE 598 Project 1: prediction to discovery.
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay, silhouette_score
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# By default, show the figures on screen. Use --no-show on a server without a display.
parser = argparse.ArgumentParser(description="SIE 598: shopping prediction and clustering")
parser.add_argument('--no-show', action='store_true', help='Save plots without opening figure windows')
args = parser.parse_args()
if args.no_show:
    plt.switch_backend('Agg')

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'SIE598_Project1_Results'
OUT.mkdir(exist_ok=True)
df = pd.read_csv(ROOT / 'online_shoppers_intention.csv')
print('Shape:', df.shape, '\nMissing:', df.isna().sum().sum(), '\nTarget:', df.Revenue.value_counts().to_dict())
print(df.describe().round(3).to_string())

# PART 1 — Explore the shopping sessions.
# First I compare the number of sessions with and without a purchase.
# I also compare PageValues for the two observed purchase outcomes.
# Each plot is saved so I can include it in my report.
def finish_figure(filename):
    """Save the current figure and display it unless --no-show was requested."""
    plt.tight_layout()
    plt.savefig(OUT / filename, dpi=160, bbox_inches='tight')
    if not args.no_show:
        plt.show()
    plt.close()

# Part 1: exploratory figures
fig, ax = plt.subplots(figsize=(6,4))
df.Revenue.map({False:'No purchase',True:'Purchase'}).value_counts().plot.bar(ax=ax)
ax.set(title='Purchase outcomes', ylabel='Number of sessions', xlabel=''); finish_figure('01_target_distribution.png')
fig, ax=plt.subplots(figsize=(6,4))
df.boxplot(column='PageValues',by='Revenue',ax=ax,showfliers=False)
fig.suptitle('');ax.set(title='Page values by actual purchase outcome',xlabel='Revenue',ylabel='PageValues');finish_figure('02_page_values.png')

# PART 2 — Predict whether a session will end in a purchase.
# I keep 20% of the data for testing. Stratification maintains the class balance.
# Scaling and encoding happen inside the pipeline, so test data is not used for fitting.
# Cross-validation selects settings using F1 rather than accuracy alone.
X=df.drop(columns='Revenue');y=df.Revenue.astype(int)
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,stratify=y,random_state=42)
cat=['Month','VisitorType']
num=[c for c in X.columns if c not in cat]
pre=ColumnTransformer([('numeric',StandardScaler(),num),('categorical',OneHotEncoder(handle_unknown='ignore'),cat)])
pipe=Pipeline([('preprocess',pre),('classifier',LogisticRegression(max_iter=3000,random_state=42))])
cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
search=GridSearchCV(pipe,{'classifier__C':[0.01,0.1,1,10],'classifier__class_weight':[None,'balanced']},scoring='f1',cv=cv,n_jobs=-1)
search.fit(X_train,y_train)
model=search.best_estimator_
pred=model.predict(X_test)
prob=model.predict_proba(X_test)[:,1]
metrics={'accuracy':accuracy_score(y_test,pred),'precision':precision_score(y_test,pred,zero_division=0),'recall':recall_score(y_test,pred,zero_division=0),'f1':f1_score(y_test,pred,zero_division=0),'roc_auc':roc_auc_score(y_test,prob)}
cm=confusion_matrix(y_test,pred)
ConfusionMatrixDisplay(cm,display_labels=['No purchase','Purchase']).plot(cmap='Blues',values_format='d');plt.title('Test-set confusion matrix');finish_figure('03_confusion_matrix.png')
RocCurveDisplay.from_predictions(y_test,prob);finish_figure('04_roc_curve.png')

# PART 3 — Connect prediction to discovery.
# I select only sessions predicted as purchases in the held-out test set.
# The actual Revenue values do not decide which sessions are clustered.
selected=X_test.loc[pred==1].copy()
if len(selected)<5: raise RuntimeError('Too few predicted-purchase sessions to cluster.')
features=['ProductRelated','ProductRelated_Duration','Administrative','Informational','BounceRates','ExitRates','PageValues']
cluster_data=selected[features].copy()
cluster_scaled=StandardScaler().fit_transform(cluster_data)

# PART 4 — Discover different shopping patterns with K-Means.
# I scale the selected behavior features so one large-valued variable does not
# dominate the distance calculation. I compare k values using silhouette scores.
# Neither Revenue nor the predicted class is used as a clustering feature.
ks=list(range(2,min(8,len(selected)-1)+1))
sil={}
for k in ks:
    labels=KMeans(n_clusters=k,n_init=10,random_state=42).fit_predict(cluster_scaled)
    sil[k]=float(silhouette_score(cluster_scaled,labels))
best_k=max(sil,key=sil.get)
km=KMeans(n_clusters=best_k,n_init=10,random_state=42)
labels=km.fit_predict(cluster_scaled)
cluster_data['Cluster']=labels
fig,ax=plt.subplots(figsize=(6,4));ax.plot(list(sil),list(sil.values()),marker='o');ax.set(xlabel='Number of clusters (k)',ylabel='Silhouette score',title='Selecting k');finish_figure('05_silhouette.png')
coords=PCA(n_components=2).fit_transform(cluster_scaled)
fig,ax=plt.subplots(figsize=(7,5));s=ax.scatter(coords[:,0],coords[:,1],c=labels,cmap='tab10',s=14,alpha=.7);fig.colorbar(s,ax=ax,label='Cluster');ax.set(xlabel='Principal component 1',ylabel='Principal component 2',title='Predicted-purchase sessions: K-Means clusters');finish_figure('06_cluster_pca.png')
# PART 5 — Compare average behaviors across clusters.
# These averages help me interpret what each cluster represents.
profile=cluster_data.groupby('Cluster').mean().round(3)
counts=cluster_data.Cluster.value_counts().sort_index()
profile.insert(0,'Count',counts)
profile.to_csv(OUT/'cluster_profiles.csv')
selected.assign(Cluster=labels).to_csv(OUT/'selected_sessions_with_clusters.csv',index=False)
# PARTS 6 AND 7 — Save the evidence used to discuss findings and limitations.
# The written report connects the two stages and discusses limitations.
results={'rows':int(len(df)),'columns':int(df.shape[1]),'no_purchase':int((y==0).sum()),'purchase':int((y==1).sum()),'missing_values':int(df.isna().sum().sum()),'train_size':len(X_train),'test_size':len(X_test),'best_params':search.best_params_,'cv_f1':float(search.best_score_),'metrics':metrics,'confusion_matrix':cm.tolist(),'selected_predicted_purchase':len(selected),'selected_actual_purchase_for_context_only':int(y_test.loc[selected.index].sum()),'k':int(best_k),'silhouette_scores':sil,'cluster_counts':{str(i):int(n) for i,n in counts.items()},'features':features,'profiles':profile.reset_index().to_dict(orient='records')}
(OUT/'results.json').write_text(json.dumps(results,indent=2))
print('\nBEST SETTINGS:',search.best_params_,'\nTEST METRICS:',metrics,'\nCONFUSION MATRIX:\n',cm,'\nSELECTED:',len(selected),'\nBEST K:',best_k,'\nPROFILES:\n',profile)
print('\nSaved outputs to:',OUT)
print('All six figures were saved as PNG files.' + (' Run without --no-show to display them.' if args.no_show else ''))
