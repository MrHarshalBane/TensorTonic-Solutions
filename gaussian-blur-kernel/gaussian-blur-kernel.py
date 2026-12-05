import math

def gaussian_kernel(size: int, sigma: float) -> list[list[float]]:
    center = size // 2
    denom = 2.0 * (sigma ** 2)
    
    kernel = []
    total_sum = 0.0
    
    for r in range(size):
        row = []
        y = r - center
        for c in range(size):
            x = c - center
            val = math.exp(-(x * x + y * y) / denom)
            row.append(val)
            total_sum += val
        kernel.append(row)
        
    for r in range(size):
        for c in range(size):
            kernel[r][c] /= total_sum
            
    return kernel
