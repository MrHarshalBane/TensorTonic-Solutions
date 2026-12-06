import torch

def train_tiny_micrograd_mlp(inputs, targets, weights, biases, learning_rate, steps):
    dtype = inputs.dtype
    device = inputs.device
    
    # Clone parameters to avoid mutating the caller's tensors
    w_list = [w.clone() for w in weights]
    b_list = [b.clone() for b in biases]
    loss_history = []
    
    def forward(x):
        activations = [x]
        h = x
        for w, b in zip(w_list, b_list):
            h = torch.tanh(h @ w.t() + b)
            activations.append(h)
        preds = h.squeeze(-1)
        loss = torch.sum((preds - targets) ** 2)
        return preds, loss, activations

    for _ in range(steps):
        preds, loss, activations = forward(inputs)
        # Record zero-dimensional pre-update loss tensor
        loss_history.append(loss.reshape(()))
        
        if inputs.shape[0] == 0:
            continue
            
        # Backward pass
        # dL/dp = 2 * (p - y), shape (B, 1)
        grad_h = (2.0 * (preds - targets)).unsqueeze(-1).to(dtype=dtype, device=device)
        
        w_grads = [None] * len(w_list)
        b_grads = [None] * len(b_list)
        
        for i in reversed(range(len(w_list))):
            h_curr = activations[i + 1]
            h_prev = activations[i]
            
            # Derivative of tanh(z) is 1 - tanh^2(z)
            delta = grad_h * (1.0 - h_curr ** 2)
            
            w_grads[i] = delta.t() @ h_prev
            b_grads[i] = torch.sum(delta, dim=0)
            
            if i > 0:
                grad_h = delta @ w_list[i]
                
        # Simultaneous gradient descent update
        for i in range(len(w_list)):
            w_list[i] = w_list[i] - learning_rate * w_grads[i]
            b_list[i] = b_list[i] - learning_rate * b_grads[i]

    # Final evaluation after all updates
    final_preds, final_loss, _ = forward(inputs)
    
    return (
        final_preds,
        final_loss.reshape(()),
        w_list,
        b_list,
        loss_history
    )
