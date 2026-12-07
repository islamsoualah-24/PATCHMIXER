import numpy as np
import torch
import matplotlib.pyplot as plt
import time

plt.switch_backend('agg')


def adjust_learning_rate(optimizer, scheduler, epoch, args, printout=True):
    # lr = args.learning_rate * (0.2 ** (epoch // 2))
    if args.lradj == 'type1':
        lr_adjust = {epoch: args.learning_rate * (0.5 ** ((epoch - 1) // 1))}
    elif args.lradj == 'type2':
        lr_adjust = {
            2: 5e-5, 4: 1e-5, 6: 5e-6, 8: 1e-6,
            10: 5e-7, 15: 1e-7, 20: 5e-8
        }
    elif args.lradj == 'type3':
        lr_adjust = {epoch: args.learning_rate if epoch < 3 else args.learning_rate * (0.9 ** ((epoch - 3) // 1))}
    elif args.lradj == 'constant':
        lr_adjust = {epoch: args.learning_rate}
    elif args.lradj == '3':
        lr_adjust = {epoch: args.learning_rate if epoch < 10 else args.learning_rate*0.1}
    elif args.lradj == '4':
        lr_adjust = {epoch: args.learning_rate if epoch < 15 else args.learning_rate*0.1}
    elif args.lradj == '5':
        lr_adjust = {epoch: args.learning_rate if epoch < 25 else args.learning_rate*0.1}
    elif args.lradj == '6':
        lr_adjust = {epoch: args.learning_rate if epoch < 5 else args.learning_rate*0.1}  
    elif args.lradj == 'TST':
        lr_adjust = {epoch: scheduler.get_last_lr()[0]}
    
    if epoch in lr_adjust.keys():
        lr = lr_adjust[epoch]
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        if printout: print('Updating learning rate to {}'.format(lr))


class EarlyStopping:
    def __init__(self, patience=7, verbose=False, delta=0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.delta = delta

    def __call__(self, val_loss, model, path):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, path):
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        torch.save(model.state_dict(), path + '/' + 'checkpoint.pth')
        self.val_loss_min = val_loss


class dotdict(dict):
    """dot.notation access to dictionary attributes"""
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__


class StandardScaler():
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def transform(self, data):
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        return (data * self.std) + self.mean


import matplotlib.pyplot as plt
import numpy as np

def visual(true, preds=None, history=None, name='./pic/test.png'):
    """
    رسم احترافي للسلاسل الزمنية مع التاريخ، التنبؤ، وتظليل الخطأ
    """
    plt.figure(figsize=(10, 4.5), dpi=300)
    
    # إعداد المحور السيني (الزمن)
    if history is not None:
        hist_len = len(history)
        pred_len = len(true)
        x_hist = np.arange(0, hist_len)
        x_pred = np.arange(hist_len, hist_len + pred_len)
        
        # رسم البيانات التاريخية (المدخلات)
        plt.plot(x_hist, history, label='History (Input)', color='#7f8c8d', linewidth=1.8)
        
        # ربط آخر نقطة في التاريخ بأول نقطة في الحقيقة والتنبؤ لمنع الانقطاع البصري
        x_true_conn = np.concatenate([[hist_len - 1], x_pred])
        y_true_conn = np.concatenate([[history[-1]], true])
        plt.plot(x_true_conn, y_true_conn, label='Ground Truth', color='#2980b9', linewidth=2.0)
        
        if preds is not None:
            y_pred_conn = np.concatenate([[history[-1]], preds])
            plt.plot(x_true_conn, y_pred_conn, label='Prediction', color='#e74c3c', linestyle='--', linewidth=2.0)
            # تظليل منطقة الخطأ بين الحقيقة والتنبؤ
            plt.fill_between(x_pred, true, preds, color='#e74c3c', alpha=0.15, label='Error Area')
            
        # خط عمودي يفصل بين الماضي والمستقبل
        plt.axvline(x=hist_len - 1, color='#2c3e50', linestyle=':', linewidth=1.5, alpha=0.8)
        plt.text(hist_len - 1, plt.ylim()[1], ' Forecast Start', verticalalignment='top', fontsize=9, color='#2c3e50')
    else:
        x_pred = np.arange(len(true))
        plt.plot(x_pred, true, label='Ground Truth', color='#2980b9', linewidth=2.0)
        if preds is not None:
            plt.plot(x_pred, preds, label='Prediction', color='#e74c3c', linestyle='--', linewidth=2.0)
            plt.fill_between(x_pred, true, preds, color='#e74c3c', alpha=0.15, label='Error Area')

    # حساب وعرض دقة هذه العينة تحديداً داخل الرسم
    if preds is not None:
        sample_mse = np.mean((true - preds) ** 2)
        sample_mae = np.mean(np.abs(true - preds))
        plt.title(f'Time Series Forecast (MSE: {sample_mse:.4f} | MAE: {sample_mae:.4f})', fontsize=12, fontweight='bold', pad=10)
    else:
        plt.title('Time Series Forecast', fontsize=12, fontweight='bold', pad=10)

    plt.xlabel('Time Steps', fontsize=10)
    plt.ylabel('Value', fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.legend(loc='best', frameon=True, facecolor='white', framealpha=0.9, fontsize=9)
    
    # إزالة الحواف العلوية واليمنى لمظهر أنظف
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(name, bbox_inches='tight', dpi=300)
    plt.close() # مهم جداً لمنع تسرب الذاكرة (Memory Leak) أثناء الاختبار

def test_params_flop(model,x_shape):
    """
    If you want to thest former's flop, you need to give default value to inputs in model.forward(), the following code can only pass one argument to forward()
    """
    model_params = 0
    for parameter in model.parameters():
        model_params += parameter.numel()
        print('INFO: Trainable parameter count: {:.2f}M'.format(model_params / 1000000.0))
    from ptflops import get_model_complexity_info    
    with torch.cuda.device(0):
        macs, params = get_model_complexity_info(model.cuda(), x_shape, as_strings=True, print_per_layer_stat=True)
        # print('Flops:' + flops)
        # print('Params:' + params)
        print('{:<30}  {:<8}'.format('Computational complexity: ', macs))
        print('{:<30}  {:<8}'.format('Number of parameters: ', params))
