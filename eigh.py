"""
Eigenvalue decomposition utility.
"""
import sys
import numpy as np
from scipy.linalg import eigh

def load_data():
	argv = sys.argv[1:]
	for idx, c in enumerate(argv):
		if c == '--matrix_data':
			in_data = argv[idx+1]
		elif c =='--output_path':
			out_path = argv[idx+1]
	A = np.loadtxt(in_data, delimiter=',')
	return A, out_path


def main():
	A, out_path = load_data()
	# Evals and Evecs
	ATA = A.T.dot(A)
	# print(ATA)
	if ATA.shape == ():
		w = np.matrix(ATA)
	else:
		w, v = eigh(ATA)
		w[::-1].sort(axis=0)
	np.savetxt(out_path, w)

if __name__ == '__main__':
    main()
