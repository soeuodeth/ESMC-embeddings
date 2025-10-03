#!/home/odeth/miniforge/bin/python
"""
Script: position_statistical_analysis.py
Descripción:
Compara dos grupos de secuencias en un MSA (ej. hidrolasas vs transferasas).  
Cuenta frecuencias por posición, calcula consensos y aplica chi² con corrección FDR.  

Uso:
    python position_statistical_analysis.py alignment.fasta key1 key2

Salida:
    - Posiciones significativas en consola
    - Archivo 'position_pvalues.tsv' con resultados detallados
"""

import sys
import numpy as np
from Bio import AlignIO
from scipy.stats import chi2_contingency
import pandas as pd
from statsmodels.stats.multitest import multipletests

def read_alignment(file):
    """Reads an alignment file and returns a list of sequences."""
    alignment = AlignIO.read(file, "fasta")
    sequences = {record.id: str(record.seq) for record in alignment}
    # sequences = [str(record.seq) for record in alignment]
    return sequences

def get_amino_acids():
    """Returns a list of standard amino acids and the gap character."""
    return list('ACDEFGHIKLMNPQRSTVWY-')  # Including gap '-'

def count_frequencies(sequences, amino_acids):
    """Counts the frequency of each amino acid at each position."""
    length = len(sequences[0])
    counts = np.zeros((length, len(amino_acids)), dtype=int)
    aa_to_index = {aa: idx for idx, aa in enumerate(amino_acids)}
    
    for seq in sequences:
        for pos, aa in enumerate(seq):
            idx = aa_to_index.get(aa, None)
            if idx is not None:
                counts[pos][idx] += 1
    return counts

def calculate_consensus_and_frequency(counts, amino_acids):
    """Calculates the consensus sequence and its frequency from amino acid counts."""
    consensus = []
    frequencies = []
    for pos_counts in counts:
        max_idx = np.argmax(pos_counts)
        consensus_aa = amino_acids[max_idx]
        total_counts = np.sum(pos_counts)
        consensus_freq = pos_counts[max_idx] / total_counts if total_counts > 0 else 0
        consensus.append(consensus_aa)
        frequencies.append(consensus_freq)
    return consensus, frequencies

def perform_statistical_tests(counts1, counts2, alpha=0.05):
    """Performs chi-squared tests and adjusts p-values for multiple testing."""
    num_positions, num_amino_acids = counts1.shape
    p_values = []
    for i in range(num_positions):
        contingency_table = np.array([counts1[i], counts2[i]])
        
        # Remove amino acids with zero counts in both groups at this position
        valid_columns = np.any(contingency_table > 0, axis=0)
        table = contingency_table[:, valid_columns]
        
        if table.shape[1] < 2:
            p_values.append(1.0)  # Cannot perform test with less than 2 categories
            continue
        
        # Perform chi-squared test
        chi2, p, dof, expected = chi2_contingency(table)
        p_values.append(p)
    
    # Multiple testing correction
    reject, pvals_corrected, _, _ = multipletests(p_values, alpha=alpha, method='fdr_bh')
    significant_positions = [(i+1, pval_corr) for i, (rej, pval_corr) in enumerate(zip(reject, pvals_corrected)) if rej]
    return significant_positions, p_values, pvals_corrected

def main(alignment_file, key1,key2,alpha=0.05):
    print("Reading alignments...")
    alignment_seqs = read_alignment(alignment_file)
    hydrolase_seqs = []
    transferase_seqs = []
    for k, v in alignment_seqs.items():
        if key1 in k:
            hydrolase_seqs.append(v)
        elif key2 in k:
            transferase_seqs.append(v)
        else:
            sys.exit(f"{k} does not match {key1} nor {key2}\n")
    
    if len(hydrolase_seqs[0]) != len(transferase_seqs[0]):
        print("Error: Alignments are not of the same length.")
        sys.exit(1)
    
    amino_acids = get_amino_acids()
    print("Counting amino acid frequencies...")
    counts_hydrolase = count_frequencies(hydrolase_seqs, amino_acids)
    counts_transferase = count_frequencies(transferase_seqs, amino_acids)
    
    print("Calculating consensus sequences and frequencies...")
    consensus_hydrolase, freq_hydrolase = calculate_consensus_and_frequency(counts_hydrolase, amino_acids)
    consensus_transferase, freq_transferase = calculate_consensus_and_frequency(counts_transferase, amino_acids)
    
    print("Performing statistical tests...")
    significant_positions, p_values, pvals_corrected = perform_statistical_tests(
        counts_hydrolase, counts_transferase, alpha=alpha)
    
    print("\nSignificant Positions after multiple testing correction (FDR):")
    print("Position\tCorrected P-value\tHydrolase Consensus (Freq)\tTransferase Consensus (Freq)")
    for pos, pval_corr in significant_positions:
        index = pos - 1
        h_consensus = consensus_hydrolase[index]
        t_consensus = consensus_transferase[index]
        h_freq = freq_hydrolase[index]
        t_freq = freq_transferase[index]
        print(f"{pos}\t\t{pval_corr:.4e}\t\t{h_consensus} ({h_freq:.2f})\t\t\t{t_consensus} ({t_freq:.2f})")
    
    # Save detailed results to a TSV file
    print("\nSaving detailed results to 'position_pvalues.tsv'...")
    positions = np.arange(1, len(p_values)+1)
    df = pd.DataFrame({
        'Position': positions,
        'P-value': p_values,
        'Corrected_P-value': pvals_corrected,
        'Hydrolase_Consensus': consensus_hydrolase,
        'Hydrolase_Consensus_Freq': freq_hydrolase,
        'Transferase_Consensus': consensus_transferase,
        'Transferase_Consensus_Freq': freq_transferase
    })
    df.to_csv('position_pvalues.tsv', sep='\t', index=False)
    print("Done.")
    print("\nResults saved in 'position_pvalues.tsv'.")

if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: position_statistical_analysis.py alignment.fasta hydrolase_key transferase_key")
    else:
        alignment_file = sys.argv[1]
        key1 = sys.argv[2]
        key2 = sys.argv[3]
        main(alignment_file,key1,key2)
