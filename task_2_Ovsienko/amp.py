import torch
import torch.nn as nn
import torch.nn.functional as F


class Autocast:

    def __init__(self, enabled=True, dtype=torch.float16):
        self.enabled = enabled and torch.cuda.is_available()
        self.target_dtype = dtype
        self._original_funcs = {}

        # Define the functions we want to intercept and cast.
        # Format: (module, function_name_string)
        self.DOWNCAST_OPS = [
            (torch, 'matmul'),
            (torch, 'bmm'),
            (F, 'linear'),
        ]
        self.UPCAST_OPS = [
            (F, 'layer_norm'),
        ]


    def _create_wrapper(self, original_func, target_dtype):
        """
        Creates a wrapper that casts inputs to the target dtype
        and calls the function with casted arguments
        """
        def wrapper(*args, **kwargs):
            """
            Wrapper that casts all inputs to the target dtype 
            and calls the function with casted arguments
            """

            # Cast all tensor arguments in args and kwargs
            ### YOUR CODE HERE
            casted_args = []
            for arg in args:
                if isinstance(arg, torch.Tensor) and torch.is_floating_point(
                        arg):
                    casted_args.append(arg.to(target_dtype))
                else:
                    casted_args.append(arg)

            casted_kwargs = {}
            for key, value in kwargs.items():
                if isinstance(value, torch.Tensor) and torch.is_floating_point(
                        value):
                    casted_kwargs[key] = value.to(target_dtype)
                else:
                    casted_kwargs[key] = value

            # Call the original function with potentially casted inputs
            ### YOUR CODE HERE
            return original_func(*casted_args, **casted_kwargs)

        return wrapper

    def __enter__(self):
        """
        Wraps all the functions from DOWNCAST_OPS and UPCAST_OPS,
        Stores original functions
        And sets wrapped functions instead of origignal ones in th module
        """
        if not self.enabled:
            return self

        # Store original functions and apply patches
        for module, func_name in self.DOWNCAST_OPS + self.UPCAST_OPS:

            # Store original function
            ### YOUR CODE HERE
            original_func = getattr(module, func_name)
            self._original_funcs[(module, func_name)] = original_func

            # Create wrapped version of the function
            # Note that you need different target_dtype for DOWNCAST_OPS and UPCAST_OPS
            ### YOUR CODE HERE
            if (module, func_name) in self.DOWNCAST_OPS:
                wrapped_func = self._create_wrapper(original_func,
                                                    self.target_dtype)
            elif (module, func_name) in self.UPCAST_OPS:
                wrapped_func = self._create_wrapper(original_func,
                                                    torch.float32)

            # Set wrapped function as attribute of the module with the same name as original function
            ### YOUR CODE HERE
            setattr(module, func_name, wrapped_func)

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """
        Restores original function
        """
        if not self.enabled:
            return False

        # Restore original functions
        ### YOUR CODE HERE
        for (module, func_name), original_func in self._original_funcs.items():
            setattr(module, func_name, original_func)
        
        # Clear the stored functions for the next use
        ### YOUR CODE HERE
        self._original_funcs.clear()

        return False


class StaticGradScaler:
    def __init__(self, scale):
        """
        scale: loss scaling coef
        """
        self._scale = scale
        self._grads_were_scaled = False
    
    def scale(self, loss):
        """Scales the loss"""
        ### YOUR CODE HERE
        if self._scale != 1.0:
            self._grads_were_scaled = True
            return loss * self._scale
        return loss
    
    def step(self, optimizer):
        """
        Performs single optimization step
        """
        # Unscale the gradients
        # Perform optimizer step
        # Skip optimizer step if there is any nan/inf in the gradient
        # Do not forget that torch accumulates gradients
        ### YOUR CODE HERE
        if self._grads_were_scaled:
            for param_group in optimizer.param_groups:
                for param in param_group['params']:
                    if param.grad is not None:
                        param.grad.div_(self._scale)

        grads_are_finite = True
        for param_group in optimizer.param_groups:
            for param in param_group['params']:
                if param.grad is not None and param.grad.requires_grad:
                    if not torch.isfinite(param.grad).all():
                        grads_are_finite = False
                        break
            if not grads_are_finite:
                break

        if grads_are_finite:
            optimizer.step()
        else:
            print("Warning: Skipping optimizer step due to nan/inf gradients")

        self._grads_were_scaled = False
    
    def update(self):
        """Updates scaling coef - no update for static scaler"""
        pass


class DynamicGradScaler:
    def __init__(self, scale, factor, patience, min_scale, max_scale):
        """
        scale: initial value of loss scaling coef
        factor: multiplier that used for scaling coef increase/decrease
        patience: how many iters there should be no nan/inf to increae scale
        min_scale: minimal allowed scaling coef value
        max_scale: maximal allowed scaling coef value
        """
        ### YOUR CODE HERE
        self.factor = factor
        self.patience = patience
        self.min_scale = min_scale
        self.max_scale = max_scale

        self._grads_were_scaled = False
        self._consecutive_good_steps = 0
        self._current_scale = scale
        self._found_nan_inf = False

    def scale(self, loss):
        """Scales the loss"""
        ### YOUR CODE HERE
        if self._current_scale != 1.0:
            self._grads_were_scaled = True
            return loss * self._current_scale
        return loss

    def step(self, optimizer):
        """
        Performs single optimization step
        """
        # Unscale the gradients
        # If there is any nan/inf in the gradient decrease scaling coef using factor
        # Note that scaling coef should be greater than min_scale
        # Perform optimizer step
        # Skip optimizer step if there is any nan/inf in the gradient
        # Do not forget that torch accumulates gradients
        ### YOUR CODE HERE
        if self._grads_were_scaled:
            for param_group in optimizer.param_groups:
                for param in param_group['params']:
                    if param.grad is not None:
                        param.grad.div_(self._current_scale)

        self._found_nan_inf = False
        for param_group in optimizer.param_groups:
            for param in param_group['params']:
                if param.grad is not None and param.grad.requires_grad:
                    if not torch.isfinite(param.grad).all():
                        self._found_nan_inf = True
                        break
            if self._found_nan_inf:
                break

        if not self._found_nan_inf:
            optimizer.step()
            self._consecutive_good_steps += 1
        else:
            self._consecutive_good_steps = 0
            print(f"Warning: Skipping optimizer step due to nan/inf gradients, scale: {self._current_scale}")

        self._grads_were_scaled = False

    def update(self):
        """Updates scaling coef"""
        # If there was no any nan/inf in the gradient patience steps, increase scaling coef using factor
        # Note that scaling coef should be smaller than max_scale
        ### YOUR CODE HERE
        if self._consecutive_good_steps >= self.patience:
            new_scale = self._current_scale * self.factor
            if new_scale <= self.max_scale:
                self._current_scale = new_scale
                print(f"Increasing scale to: {self._current_scale}")
            self._consecutive_good_steps = 0
        elif self._consecutive_good_steps == 0:
            new_scale = self._current_scale / self.factor
            if new_scale >= self.min_scale:
                self._current_scale = new_scale
                print(f"Decreasing scale to: {self._current_scale}")
