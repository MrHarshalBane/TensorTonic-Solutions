import numpy as np

def gaussian_naive_bayes(X_train: list[list[float]], y_train: list[int], X_test: list[list[float]]) -> list[int]:
    X_train = np.array(X_train, dtype=np.float64)
    y_train = np.array(y_train, dtype=np.int64)
    X_test = np.array(X_test, dtype=np.float64)
    
    n_samples = len(y_train)
    classes = np.unique(y_train)
    eps = 1e-9
    
    # Store parameters per class
    priors = {}
    means = {}
    variances = {}
    
    for c in classes:
        X_c = X_train[y_train == c]
        priors[c] = len(X_c) / n_samples
        means[c] = np.mean(X_c, axis=0)
        # ddof=0 ensures population variance (dividing by n_c)
        variances[c] = np.var(X_c, axis=0, ddof=0) + eps
        
    predictions = []
    
    for x in X_test:
        best_class = None
        max_log_posterior = -np.inf
        
        for c in classes:
            log_prior = np.log(priors[c])
            # Vectorized Gaussian log-likelihood across all features j
            log_likelihood = np.sum(
                -0.5 * np.log(2.0 * np.pi * variances[c]) 
                - ((x - means[c]) ** 2) / (2.0 * variances[c])
            )
            log_posterior = log_prior + log_likelihood
            
            if log_posterior > max_log_posterior:
                max_log_posterior = log_posterior
                best_class = int(c)
                
        predictions.append(best_class)
        
    return predictions
