import numpy as np
import matplotlib.pyplot as plt

def read_file():
	data_pr = np.loadtxt("PageRank/output22/part-r-00000", delimiter=",", dtype='float64')
	data_deg = np.loadtxt("Degree/output1/part-r-00000", delimiter=",", dtype='int32')
	return data_pr, data_deg

def top_five():
	data_pr, data_deg = read_file()
	# data = data[data[:,1].argsort()]
	# print(data_deg[:,1])

def plot():
	data_pr, data_deg = read_file()
	data_pr = data_pr[data_pr[:,0].argsort()]
	data_deg = data_deg[data_deg[:,0].argsort()]
	plt.scatter(data_deg[:,1], data_pr[:,1], c='b')
	plt.show()

def gradient_descend():
	


def main():
	# top_five()
	plot()

if __name__ == '__main__':
    main()
