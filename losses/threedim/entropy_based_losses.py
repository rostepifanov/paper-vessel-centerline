import torch
import torch.nn.functional as F

from functools import partial

from losses.misc import __reduction_loss
from losses.checkers import _average_value_checker, _reduction_value_checker, _3d_shape_asserter

def __get_args_dict(func, args, kwargs):
    args_count = func.__code__.co_argcount
    args_names = func.__code__.co_varnames[:args_count]

    if func.__defaults__:
        args_defaults_count = len(func.__defaults__)
        args_defaults_names = args_names[-args_defaults_count:]

        args_dict = { **dict(zip(args_defaults_names, func.__defaults__)),
                      **dict(zip(args_names, args)) }
    else:
        args_dict = dict(zip(args_names, args))

    if func.__code__.co_kwonlyargcount:
        kwargs_dict = {**func.__kwdefaults__, **kwargs}
    else:
        kwargs_dict = kwargs

    return {**args_dict, **kwargs_dict}

def check_arguments(func, checkers=[]):
    def wrapper_func(*args, **kwargs):
        for checker in checkers:
            checker(__get_args_dict(func, args, kwargs))

        return func(*args, **kwargs)
    return wrapper_func

@partial(check_arguments, checkers=[_average_value_checker, _reduction_value_checker, _3d_shape_asserter])
def cross_entropy_with_logits_loss( y_masks_batch,
                                    pred_logits_batch,
                                    *,
                                    average='binary',
                                    activation='softmax',
                                    reduction='mean',
                                    parameters=dict(),
                                    hyperparameters=dict() ):
    """ y_masks_batch size [batch_size, depth, height, width]
        pred_logits_batch [batch_size, nclasses, depth, height, width]
    """

    if parameters.get('nclasses', None) is not None:
        assert pred_logits_batch.shape[1] == parameters.get('nclasses', None)
    else:
        nclasses = pred_logits_batch.shape[1]

    if nclasses == 1:
        pred_logits_batch = pred_logits_batch.squeeze(1)
        ce_loss_batch = F.binary_cross_entropy_with_logits(pred_logits_batch, y_masks_batch, reduction='none')
    else:
        if activation == 'softmax':
            ce_loss_batch = F.cross_entropy(pred_logits_batch, y_masks_batch, reduction='none')
        elif activation == 'sigmoid':
            raise NotImplemented()
        else:
            raise ValueError()

    ce_loss_batch = torch.mean(ce_loss_batch, dim=(1, 2, 3))
    ce_loss = __reduction_loss(ce_loss_batch, reduction)

    return ce_loss

@partial(check_arguments, checkers=[_average_value_checker, _reduction_value_checker, _3d_shape_asserter])
def focal_with_logits_loss( y_masks_batch,
                            pred_logits_batch,
                            *,
                            average='binary',
                            activation='softmax',
                            reduction='mean',
                            parameters=dict(),
                            hyperparameters=dict(gamma=1) ):
    """ y_masks_batch size [batch_size, depth, height, width]
        pred_logits_batch [batch_size, nclasses, depth, height, width]
    """

    if parameters.get('nclasses', None) is not None:
        assert pred_logits_batch.shape[1] == nclasses
    else:
        nclasses = pred_logits_batch.shape[1]

    if nclasses == 1:
        raise NotImplemented()
    else:
        if activation == 'softmax':
            ce_loss_batch = F.cross_entropy(pred_logits_batch, y_masks_batch, reduction='none')
            pred_probs_batch = torch.exp(-ce_loss_batch)

            fl_loss_batch = ce_loss_batch * (1 - pred_probs_batch)**hyperparameters['gamma']
        elif activation == 'sigmoid':
            raise NotImplemented()
        else:
            raise ValueError()

    fl_loss_batch = torch.mean(fl_loss_batch, dim=(1, 2, 3))
    fl_loss = __reduction_loss(fl_loss_batch, reduction)

    return fl_loss
