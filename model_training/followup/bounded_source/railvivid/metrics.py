from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.metrics import average_precision_score,roc_auc_score,precision_recall_fscore_support,confusion_matrix,precision_recall_curve
from .common import finite
from .errors import DataIntegrityError
from .events import EventScorer, coverage_intervals, event_metrics

def classification_metrics(labels,probabilities,threshold=.5,bins=10):
    y=np.asarray(labels);p=np.asarray(probabilities,dtype=float)
    if y.ndim!=1 or p.ndim!=1 or len(y)!=len(p):raise DataIntegrityError('Labels and probabilities must be matching one-dimensional arrays')
    if not np.isin(y,[-1,0,1]).all():raise DataIntegrityError('Labels must be -1 (ambiguous), 0 or 1')
    finite(p,'predicted probabilities')
    if ((p<0)|(p>1)).any():raise DataIntegrityError('Probabilities must be in [0,1]')
    mask=np.isin(y,[0,1]);y=y[mask].astype(int);p=p[mask]
    if not len(y):raise DataIntegrityError('No binary-labelled observations to evaluate')
    predicted=(p>=threshold).astype(int)
    precision,recall,f1,_=precision_recall_fscore_support(y,predicted,average='binary',zero_division=0)
    both=len(np.unique(y))==2;clipped=np.clip(p,1e-12,1-1e-12)
    ece=0.;reliability=[]
    for i in range(bins):
        member=(p>=i/bins)&(p<(i+1)/bins if i<bins-1 else p<=1)
        if member.any():
            confidence=float(p[member].mean());fraction=float(y[member].mean());count=int(member.sum())
            ece+=count/len(y)*abs(confidence-fraction)
            reliability.append({'bin':i,'count':count,'mean_probability':confidence,'positive_fraction':fraction})
    # Selective risk is classification error, ordered by distance from probability .5.
    order=np.argsort(-abs(p-.5),kind='stable');error=(predicted[order]!=y[order]).astype(float)
    selective=np.cumsum(error)/np.arange(1,len(y)+1)
    return {'observations':len(y),'ignored_ambiguous':int((~mask).sum()),'positive':int(y.sum()),'prevalence':float(y.mean()),
        'precision':float(precision),'recall':float(recall),'f1':float(f1),'roc_auc':float(roc_auc_score(y,p)) if both else None,
        'average_precision':float(average_precision_score(y,p)) if both else None,'threshold':float(threshold),
        'confusion_matrix':confusion_matrix(y,predicted,labels=[0,1]).tolist(),'brier':float(np.mean((p-y)**2)),
        'negative_log_likelihood':float(-np.mean(y*np.log(clipped)+(1-y)*np.log1p(-clipped))),
        'ece':float(ece),'reliability_bins':reliability,'aurc_classification_error':float(selective.mean())}

def fit_temperature(labels,logits):
    y=np.asarray(labels);z=np.asarray(logits,dtype=float);mask=np.isin(y,[0,1]);y=y[mask];z=z[mask]
    if len(np.unique(y))<2:raise DataIntegrityError('Temperature calibration needs both validation classes')
    finite(z,'validation logits')
    def objective(logt):
        scaled=z/np.exp(logt)
        return np.mean(np.logaddexp(0,scaled)-y*scaled)
    result=minimize_scalar(objective,bounds=(-3,3),method='bounded')
    if not result.success:raise DataIntegrityError('Validation temperature optimization failed')
    return float(np.exp(result.x))

def score_thresholds(probabilities):
    """Enumerate distinct active sets, including a threshold that emits no alerts."""
    scores = np.asarray(probabilities, dtype=float)
    finite(scores, "predicted probabilities")
    if not len(scores) or ((scores < 0) | (scores > 1)).any():
        raise DataIntegrityError("Threshold candidates need nonempty probabilities in [0, 1]")
    return np.r_[np.unique(scores), np.nextafter(1.0, np.inf)]


def select_threshold(validation, sites, settings):
    probabilities = validation.probability.to_numpy(dtype=float)
    mask = validation.label.isin([0, 1]).to_numpy()
    labels = validation.label.to_numpy()[mask]
    if set(labels) != {0, 1}:
        raise DataIntegrityError("Threshold selection needs both validation classes")
    candidates = score_thresholds(probabilities)
    if settings["threshold"] == "max_f1":
        precision, recall, thresholds = precision_recall_curve(labels, probabilities[mask])
        precision, recall = precision[:-1], recall[:-1]
        denominator = precision + recall
        f1 = np.divide(2 * precision * recall, denominator, out=np.zeros_like(denominator), where=denominator > 0)
        return float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])
    if settings["threshold"] != "false_alarm_budget":
        raise DataIntegrityError("Unknown validation threshold policy")

    scorer = EventScorer(validation, sites, settings["event_tolerance_m"], settings["event_merge_gap_m"])
    if not scorer.distance_m or not scorer.site_traversals:
        raise DataIntegrityError("Need validation route/site coverage for false-alarm operating point")

    best = None
    for threshold in candidates:
        metrics, _ = scorer.score(threshold)
        false_alarm_rate = metrics["false_alarms_per_km"]
        if false_alarm_rate <= settings["false_alarm_budget_per_km"]:
            objective = (metrics["event_recall"], -false_alarm_rate, -metrics["flagged_distance_km"], float(threshold))
            if best is None or objective > best:
                best = objective
    if best is None:
        raise DataIntegrityError("No validation threshold satisfies the requested policy")
    return best[-1]


def clustered_ap_interval(predictions,repeats=1000,seed=73):
    p=predictions.loc[predictions.label.isin([0,1])];runs=sorted(p.run_id.unique());sites=sorted(p.site_id.unique())
    if len(runs)<2 or len(sites)<2:return {'lower':None,'upper':None,'reason':'Fewer than two run/site clusters'}
    ri=pd.Categorical(p.run_id,categories=runs).codes;si=pd.Categorical(p.site_id,categories=sites).codes
    y=p.label.to_numpy();score=p.probability.to_numpy();rng=np.random.default_rng(seed);values=[]
    for _ in range(repeats):
        rw=np.bincount(rng.integers(0,len(runs),len(runs)),minlength=len(runs));sw=np.bincount(rng.integers(0,len(sites),len(sites)),minlength=len(sites));weight=rw[ri]*sw[si]
        if weight[y==0].sum() and weight[y==1].sum():values.append(average_precision_score(y,score,sample_weight=weight))
    if not values:return {'lower':None,'upper':None,'reason':'All bootstrap draws degenerate'}
    return {'lower':float(np.percentile(values,2.5)),'upper':float(np.percentile(values,97.5)),'valid_draws':len(values),
        'run_clusters':len(runs),'spatial_clusters':len(sites),'method':'two-way pigeonhole resampling; small-cluster exploratory interval, not independent-defect certainty'}
