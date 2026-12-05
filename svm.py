from nn import ExperimentConfig, load_mnist_csv, stratified_subset, \
     confusion_matrix_10, save_confusion_plot, save_accuracy_plot, write_history, \
     train_configuration

#import utils.argparser as argparse
#import utils.helper as help
import utils.mnist_reader as reader
import numpy as np
from qpsolvers import solve_qp
import math
from typing import Iterable


T_SHIRT_TOP = 0
TROUSER = 1
PULLOVER = 2
DRESS = 3
COAT = 4
SANDAL = 5
SHIRT = 6
SNEAKER = 7
BAG = 8
ANKLE_BOOT = 9

'''
    Polynomial kernel function
'''
def K(x, y):
    return (x @ y.T)**2

'''

'''
def train(X, y):
    '''
    To get P_jk = t_jt_k(x_j * x_k)
    where j, k are indices over the rows,
    t_j, t_k are the classifications for rows j, k,
    x_j, x_k are the data at rows j, k    '''

    #np.outer gives us a table of every product of a t_j and t_k
    t_jt_k = np.outer(y, y)

    #use the kernel function to fill the table of x_jx_k
    x_jx_k = K(X, X)

    #Multiply them for a table of every P_jk
    P = t_jt_k * (x_jx_k)

    #linear part     
    q = np.ones(len(X)) * -1

    ''' 
        Solve for a(penalty parameters) with constraints: 
            G_{i,i} * a_i <= 0, where G is a diagonal of -1s and a is a column of penalty parameters
            Sum(a_it_i) = 0
    '''
    G = np.identity(len(X)) * -1 #diagonal of -1s
    h = np.zeros(len(X)) #right side of the inequality

    #solve QP to get list of penalty parameters. 
    penalties = solve_qp(P, q, G, h, y, np.array([0]), solver="clarabel", verbose=False)
    if penalties is None:
            print("No solution found")
            exit()

    #find the biggest jump in penalty size to determine the "zero" cutoff from solver
    #sort the penalties descending, then divide each one by the next
    sorted = np.sort(penalties)[::-1] # sort descending
    ratios = sorted[:-1]/sorted[1:] #a_i / a_{i+ 1}
    epsilon_index = np.argmax(ratios) + 1    
    
    #filter for data points with non-zero (> tiny number) penalty. This is the support vector
    sv_mask = penalties > sorted[epsilon_index]
    sv_alpha = penalties[sv_mask]
    sv_y = y[sv_mask]
    sv_x = X[sv_mask]

    #get weight vector
    #weights = (sv_alpha * sv_y) @ sv_x

    #get b for boundary line equation using average of the support vectors
    #b for support vector v = t_v - Sum(alpha_k*t_k*K(x_k, x_v))
    
    inner_sum = (sv_alpha * sv_y) @ K(sv_x, sv_x)
    b_vector = sv_y - inner_sum
    b = np.mean(b_vector)

    return (sv_alpha, sv_x, sv_y, b)

'''
    trains each class against each other class, producing 45 classifiers [(10 x 9] / 2
'''

def train_class_pairs(X, y, classes):  
    print("training class pairs\n-----")

    n = len(classes)
    classifiers = np.empty((n, n), dtype=object)

    for i in range(n - 1):
        for j in range(i + 1, n):            
            pair_mask = np.isin(y, [i, j])

            masked_X = X[pair_mask]
            masked_y = np.where(y[pair_mask] == classes[i], 1, -1)
                        
            classifiers[i, j] = (train(masked_X, masked_y))

    return classifiers

def classify(new_x, alpha, X, y, b):
    result = 0
    rows = len(alpha)

    for i in range(rows):
        result += alpha[i] * y[i] * K(X[i], new_x)#(X[i] @ new_x)

    return result + b >= 0 

def classify_vote(new_x, classifiers, classes):
    #print("starting vote\n----------")
    n = len(classes)

    votes = np.zeros(n)
    for i in range(n - 1):        
        for j in range(i + 1, n):
            classifier = classifiers[i, j]
            is_i = classify(new_x, classifier[0], classifier[1], classifier[2], classifier[3])
            if is_i:
                votes[i] += 1
            else:
                votes[j] += 1

    return np.argmax(votes) #votes index corresponds to class

def main(argv: Iterable[str] | None = None) -> int:
    rng = np.random.default_rng(seed=42)
    train_sample_size = 10000
    test_sample_size = 1000


    X_train, y_train = reader.load_mnist('data/', kind='train')
    X_test, y_test = reader.load_mnist('data/', kind='t10k')

    X_train = X_train / 255
    X_test = X_test / 255
    classes = np.array([T_SHIRT_TOP, TROUSER, PULLOVER, DRESS, \
                COAT, SANDAL, SHIRT, SNEAKER, BAG, ANKLE_BOOT])

    shuffled_indices = np.random.permutation(len(X_train))
    X_train_shuffled = X_train[shuffled_indices]
    y_train_shuffled = y_train[shuffled_indices]

    shuffled_indices = np.random.permutation(len(X_test))
    X_test_shuffled = X_test[shuffled_indices]
    y_test_shuffled = y_test[shuffled_indices]


    train_sample_indices = rng.choice(len(X_train_shuffled), size=train_sample_size, replace=False)
    classifiers = train_class_pairs(X_train_shuffled[train_sample_indices], y_train_shuffled[train_sample_indices], classes)
    test_sample_indices = rng.choice(len(X_test_shuffled), size=test_sample_size, replace=False)
    X_test_sample = X_test_shuffled[test_sample_indices]

    total_correct = 0
    with open("svm_test_output.txt", "w") as f:
        pass
    with open("svm_test_output.txt", "a") as f:
        for i in range(test_sample_size):
            correct = (classify_vote(X_test_sample[i], classifiers, classes) == y_test_shuffled[test_sample_indices][i])
            total_correct += correct
            f.write(str(correct)+"\n")

        f.write(str(total_correct/test_sample_size))

if __name__ == "__main__":
    main()
    



   



