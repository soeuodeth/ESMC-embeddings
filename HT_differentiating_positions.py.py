#!/home/alejandro/bin/yopython
from signal import signal, SIGPIPE, SIG_DFL
signal(SIGPIPE,SIG_DFL)

"""
Description:
Realiza análisis estadístico posicional sobre un alineamiento múltiple (MSA).
- Convierte un FASTA (MSA) a DataFrame por posición usando una secuencia de referencia (Hb469).
- Filtra columnas con demasiados gaps, cuenta aminoácidos y categorías,
  y realiza pruebas chi-cuadrado por posición entre dos grupos (prefijo H vs T).
- Re-analiza posiciones en una versión 3Di del alineamiento y exporta resultados.
- Guarda un MSA recortado (sin columnas con muchos gaps) y permite exportes por cluster/posición.

Requisitos:
    - Python (ej. entorno con yopython)
    - pandas, numpy, scipy, scikit-learn, matplotlib
    - Archivo de clasificaciones de aminoácidos en:
      /home/alejandro/Dropbox/work/gloria_amilasa/input/amino_acid_classifications.tsv

Assunciones importantes:
    - El MSA incluye una secuencia llamada "Hb469" (referencia). Si no se encuentra, el script terminará.
    - Las entradas en el FASTA deben seguir el formato clásico: >name\\nSEQUENCE
    - Clasificación de grupos H/T se infiere por los prefijos en los nombres de las secuencias.

Usage:
    python msa_count_gaps.py alignment.fa

Input:
    - FASTA de alineamiento (ej. allpdb_aa.fa)
    - Archivo de clasificaciones de aminoácidos (ver ruta en el código)

Output:
    - allpdb_aa.recortado.fa   (MSA recortado sin columnas con >=5 gaps)
    - Salidas impresas por pantalla con posiciones significativas (p < 1e-10)
    - Posibles TSV/FASTA adicionales si se descomenta/exporta lógica extra

Notas:
    - Ajusta la lista `amino_acids` si trabajas con símbolos diferentes.
    - Puedes cambiar el umbral de gaps (actualmente <5) en la función get_good_cols.
"""
# %% ======== imports =========
import sys
import os
import re
from glob import glob
import pandas as pd
from matplotlib import pyplot as plt
import numpy as np
from scipy.stats import chi2_contingency
from sklearn.metrics import normalized_mutual_info_score
from math import log

# %% ========== functions =======
def msa_to_df(fasta):
    seqs = {}
    with open(fasta,'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('>'):
                name = line.split()[0][1:]
                seqs[name]=''
            else:
                seqs[name] += line
    if not 'Hb469' in seqs:
        sys.exit(f"Can't find seq for Hb469")
    Hb469 = seqs['Hb469']
    chars = {name:list(seq) for name,seq in seqs.items()}
    return pd.DataFrame(chars).T, Hb469

def save_msa(df,file):
    with open(file,'w') as f:
        for idx,row in df.iterrows():
            f.write(f">{idx}\n{''.join(row.values)}\n")

def count_amino_acids(df):
    counts = pd.DataFrame(index=amino_acids, columns=df.columns)

    for col in df.columns:
        counts[col] = df[col].value_counts().reindex(amino_acids, fill_value=0)

    return counts

def count_categos_off(df):
    categos = pd.unique(df.values.ravel()).astype(str)
    categos = sorted([x for x in categos if x!='-'])
    counts = pd.DataFrame(0,index=categos, columns=df.columns)

    for col in df.columns:
        counts[col] = df[col].value_counts().reindex(categos, fill_value=0)

    return counts

def count_categos(df):
    categos = pd.unique(df.values.ravel())
    categos = sorted([x for x in categos if x != '-'])
    
    # Initialize the counts DataFrame with zeros
    counts = pd.DataFrame(0, index=categos, columns=df.columns)

    # Count values in each column
    for col in df.columns:
        # Count values excluding '-'
        counts[col] = df[col][df[col] != '-'].value_counts().reindex(categos, fill_value=0)

    return counts

def pos2chi_square(H_cnts,T_cnts):
    p_values = {}
    for col in H_cnts.columns:
        a = H_cnts[col].values
        b = T_cnts[col].values
        contingency_table = np.array([a,b])
        contingency_table = contingency_table[:, np.sum(contingency_table, axis=0) > 0]
        if contingency_table.shape[1] <2:
            # print(f"{col} is empty",file=sys.stderr)
            continue
        chi2, p_value, _, _ = chi2_contingency(contingency_table)
        p_values[col] = p_value
    return p_values

def get_good_cols(df):
    gap_count = df.apply(lambda col: (col == '-').sum())
    good_cols = df.loc[:,gap_count<5].copy()
    print(good_cols.shape)
    return good_cols

def recode(df, code):
    df = df.copy()
    for i, aas in enumerate(code):
        df.replace(to_replace=f"[{aas}]", value=i+1, regex=True, inplace=True)
    return df

def read_classifications():
    classes = {}
    with open("/home/alejandro/Dropbox/work/gloria_amilasa/input/amino_acid_classifications.tsv") as f:
        _ = f.readline()
        for line in f:
            line = line.strip()
            name, *categos = line.split("\t")
            classes[name] = [x.replace(' ','') for x in categos if x]
    return classes
def compare_symbols(H_pcnt,T_pcnt):
    pairs ={}
    for symb in H_pcnt.index:
        if H_pcnt[symb] != 0 or T_pcnt[symb]!=0:
            pairs[symb] = (H_pcnt[symb],T_pcnt[symb])
    if len(pairs) > 3:
        sorted_pairs = dict(sorted(pairs.items(), key= lambda x: abs(log(((x[1][0]+5) / (x[1][1]+5)))), reverse=True))
    else:
        sorted_pairs = dict(sorted(pairs.items()))
    parts = [f"{k}:{v[0]}|{v[1]}" for k,v in sorted_pairs.items()]
    return ' '.join(parts)

def Hb469_pos(pos):
    Hb469p=pos +1 - Hb469[0:pos].count('-')
    HB469aa=Hb469[pos]
    return Hb469p, HB469aa

# %% ========== main =========
    
if __name__ == '__main__':
    # Note, in this analysis the reference protein was called Hb469
    # It is the amylase of Thermotoga maritima

    if len(sys.argv) != 2:
        sys.exit("msa_count_gaps.py <fasta>")
        
    fasta = sys.argv[1]
    amino_acids = list('ACDEFGHIKLMNPQRSTVWY-')
    pd.set_option('display.max_rows', None)
    pd.set_option('display.max_columns', None)
    # pd.set_option('future.no_silent_downcasting', True)
    classes =read_classifications()
    fasta3di = fasta.replace('_aa','_3di')
    trim= fasta.replace('.fa','_trim.fa')
    df,Hb469 = msa_to_df(fasta)
    good_cols = get_good_cols(df) # El df recortado

    # Salva el alineamiento recortado
    save_msa(good_cols, 'allpdb_aa.recortado.fa')
    sys.exit()


    keep_cols = good_cols.columns
    renum = {}
    for i, v in enumerate(good_cols.columns):
        renum[v]=i+1
    Hdf = good_cols.loc[good_cols.index.str.startswith('H')]
    Tdf = good_cols.loc[good_cols.index.str.startswith('T')]

    print(''.join(Hdf.loc['Hb469'].astype(str)))
    print(''.join(Tdf.loc['Tb464'].astype(str)))
    H_cnts = count_amino_acids(Hdf)
    T_cnts = count_amino_acids(Tdf)


    H_pcnt = H_cnts.apply(lambda x:(x/x.sum()) *100).astype(int)
    T_pcnt = T_cnts.apply(lambda x:(x/x.sum()) *100).astype(int)

    # Analyze plain amino acids
    p_values = pos2chi_square(H_cnts,T_cnts)
    p_values = {k:v for k,v in p_values.items() if v < 1e-10}
    p_values = dict(sorted(p_values.items(), key=lambda x:x[1]))
    print('amino_acids', amino_acids)
    for k,v in p_values.items():
        compare = compare_symbols(H_pcnt[k],T_pcnt[k])
        Hb469p,Hb469aa = Hb469_pos(k)
        print(f"  {k}\t{renum[k]}\t{Hb469p}\t{Hb469aa}\t{v:.3g}\t{compare}\taa")

    # Analyze aminoacids' categories
    for class_name, categos in classes.items():
        recoded = recode(good_cols, categos)
        Hdf = recoded.loc[recoded.index.str.startswith('H')]
        Tdf = recoded.loc[recoded.index.str.startswith('T')]
        H_cnts = count_categos(Hdf)
        T_cnts = count_categos(Tdf)

        H_pcnt = (H_cnts / H_cnts.sum()) * 100
        H_pcnt = H_pcnt.fillna(0).astype(int)
        T_pcnt = (T_cnts / T_cnts.sum()) * 100
        T_pcnt = T_pcnt.fillna(0).astype(int)


        p_values = pos2chi_square(H_cnts,T_cnts)
        p_values = {k:v for k,v in p_values.items() if v < 1e-10}
        p_values = dict(sorted(p_values.items(), key=lambda x:x[1]))
        print(class_name, categos)
        for k,v in p_values.items():
            Hb469p,Hb469aa = Hb469_pos(k)
            compare = compare_symbols(H_pcnt[k],T_pcnt[k])
            print(f"  {k}\t{renum[k]}\t{Hb469p}\t{Hb469aa}\t{v:.3g}\t{compare}\t{class_name}\t{categos}")

    # Analyze the 3di
    df,_ = msa_to_df(fasta3di)
    good_cols = df.loc[:,keep_cols]
    Hdf = good_cols.loc[good_cols.index.str.startswith('H')]
    Tdf = good_cols.loc[good_cols.index.str.startswith('T')]

    print(''.join(Hdf.loc['Hb469'].astype(str)))
    print(''.join(Tdf.loc['Tb464'].astype(str)))

    H_cnts = count_amino_acids(Hdf)
    T_cnts = count_amino_acids(Tdf)

    H_pcnt = H_cnts.apply(lambda x:(x/x.sum()) *100).astype(int)
    T_pcnt = T_cnts.apply(lambda x:(x/x.sum()) *100).astype(int)

    p_values = pos2chi_square(H_cnts,T_cnts)
    p_values = {k:v for k,v in p_values.items() if v < 1e-10}
    p_values = dict(sorted(p_values.items(), key=lambda x:x[1]))
    print('3di', amino_acids)
    for k,v in p_values.items():
        compare = compare_symbols(H_pcnt[k],T_pcnt[k])
        Hb469p = Hb469_pos(k)
        print(f"  {k}\t{renum[k]}\t{Hb469p}\t{v:.3g}\t{compare}\t3di")
