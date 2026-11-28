"""Build trial table (labels, targets, splits, official-768 alignment, human P(yes)). Pure csv/parquet, no pickle.
Usage: python -I build_trials.py <data_root>  -> <data_root>/meta/trials.parquet + trials_summary.json"""
import sys, os, glob, json
import numpy as np, pandas as pd

R = sys.argv[1]
M = os.path.join(R, 'meta')
rd = pd.read_parquet(os.path.join(M, 'readout_meta.parquet'))
te = pd.read_parquet(os.path.join(M, 'test_meta.parquet'))
df = pd.concat([rd, te], ignore_index=True)
df['property'] = df.scenario.str.split('_').str[0]
df['stim_ID'] = np.where(df.split == 'test', df.scenario_dir + '_' + df.subdir + '_' + df.num + '_img', '')
T = os.path.join(R, 'extracted/test/testdata_v1')
off = []
for f in sorted(glob.glob(T + '/physionpp-*_merge_*.csv')):
    d = pd.read_csv(f)
    d['stim_ID'] = d.filenames.str.replace('.mp4', '', regex=False)
    d['csv'] = os.path.basename(f)
    off.append(d[['stim_ID', 'target_hit_zone_labels', 'start_frame_for_prediction', 'csv']])
off = pd.concat(off)
assert off.stim_ID.is_unique and len(off) == 768
df = df.merge(off.rename(columns={'target_hit_zone_labels': 'csv_label', 'start_frame_for_prediction': 'csv_sfp'}), on='stim_ID', how='left')
df['official'] = df.csv.notna()
o = df[df.official]
chk = dict(official_matched=int(len(o)), official_unmatched=int(768 - len(o)),
           csv_label_mismatch=int((o.csv_label.astype(str) != o.label.astype(str)).sum()),
           csv_sfp_mismatch=int((o.csv_sfp.astype(int) != o.sfp).sum()))
H = os.path.join(R, 'extracted/human/humans')
hs = []
for f in sorted(glob.glob(H + '/human_accuracy-*_pilot-pilot_run2_*.csv')):
    d = pd.read_csv(f)
    lab = d.target_hit_zone_label.astype(str) == 'True'
    d['human_pyes'] = np.where(lab, d.correct, 1 - d.correct)
    d['human_acc'] = d.correct; d['human_n'] = d.c
    hs.append(d[['stim_ID', 'human_pyes', 'human_acc', 'human_n']])
hs = pd.concat(hs)
df = df.merge(hs, on='stim_ID', how='left')
chk['human_matched_official'] = int(df[df.official].human_pyes.notna().sum())
df['pair_key'] = np.where(df.split == 'test', df.scenario + '|' + df.subdir + '|' + df.num, '')
tt = df[df.official]
pk = tt.groupby('pair_key').agg(n=('uid', 'size'), mx=('human_acc', 'max'), mn=('human_acc', 'min'))
chk['official_pairs_complete'] = int((pk.n == 2).sum()); chk['official_singletons'] = int((pk.n == 1).sum())
df['pair_easy'] = df.pair_key.map((pk.mx > 2 / 3) & (pk.n == 2)).astype('boolean').fillna(False).astype(bool) & df.official
df['pair_hard'] = df.pair_key.map((pk.mn < 1 / 3) & (pk.n == 2)).astype('boolean').fillna(False).astype(bool) & df.official
df['y_ocp'] = df.label.astype(int)
df['mass_task'] = df.scenario.isin(['mass_collision', 'mass_waterpush'])
df['y_logmass'] = np.where(df.mass_task, np.log10(df.target_mass), np.nan)
df['starmass_task'] = df.property.eq('mass')
df['y_logstarmass'] = np.where(df.starmass_task, np.log10(df.star_mass), np.nan)
df['y_speed'] = df.speed_mean_obs
df['y_logspeed'] = np.log10(df.speed_mean_obs + 1e-3)
df['flag_contact_before_sfp'] = df.label & (df.first_contact >= 0) & (df.first_contact < df.sfp)
rng = np.random.default_rng(20261024)
df['cv5'] = -1
for _, g in df[df.split == 'readout'].groupby(['scenario', 'y_ocp']):
    idx = g.index.to_numpy()[rng.permutation(len(g))]
    df.loc[idx, 'cv5'] = (np.arange(len(g)) + int(rng.integers(5))) % 5
df['set'] = np.where(df.split == 'test', 'test', np.where(df.cv5 == 0, 'val', 'fit'))
df = df.sort_values(['split', 'scenario_dir', 'subdir', 'num']).reset_index(drop=True)
df.to_parquet(os.path.join(M, 'trials.parquet'))
summ = dict(check=chk,
            counts=df.groupby(['set', 'property']).size().unstack(fill_value=0).to_dict(),
            official_by_property=df[df.official].groupby('property').agg(n=('uid', 'size'), pos=('y_ocp', 'sum')).to_dict(),
            easy=int(df.pair_easy.sum()), hard=int(df.pair_hard.sum()),
            flag_contact_before_sfp=df[df.flag_contact_before_sfp].uid.tolist())
json.dump(summ, open(os.path.join(M, 'trials_summary.json'), 'w'), indent=1, default=str)
print(json.dumps(summ, default=str))
