"""
Singular value decomposition utility.
"""
import sys
import numpy as np
from scipy.linalg import svd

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
	# Singular-value decomposition
	A, out_path = load_data()
	# SVD
	if A.shape == ():
		s = np.matrix(A)
	else:
		U, s, VT = svd(A)
	np.savetxt(out_path, s)

if __name__ == '__main__':
    main()
