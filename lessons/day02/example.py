"""第 2 课。只用 Python 标准库，对比试探更新、梯度更新和推理。"""

import argparse
import math


def predict(x: float, weight: float) -> float:

    return x * weight


def loss(x: float, target: float, weight: float) -> float:
    # Y = (xw - target)²
    # x = 2 weight = 5 target = 6
    # 计算预测值与目标值的差，再平方得到损失
    error = predict(x, weight) - target
    current =  error ** 2
    #print(f"for-2 计算损失: error={error:.4f}  current={current:.4f}")
    return current

def lossTo(x: float, target: float, weight: float, current: float) -> float:
    candidate = loss(x, target, weight)
    #print(f"试探 w={weight:.9g}，损失 {candidate:.6g} < {current:.6g} {candidate < current}")
    return candidate


def train(x: float, target: float, weight: float, step: float) -> float:
    """沿损失下降的方向试探，走不动时将步长减半并重新判断方向。"""
    min_step = 0.000001
    direction = 0
    current_loss = loss(x, target, weight)

    for _ in range(1000):
        if current_loss == 0:
            print("损失为 0，停止搜索")
            break

        if direction >= 0 and (update_loss := lossTo(x, target, weight + step, current_loss)) < current_loss:
            weight += step
            direction = 1
        elif direction <= 0 and (update_loss := lossTo(x, target, weight - step, current_loss)) < current_loss:
            weight -= step
            direction = -1
        else:
            # 试探失败，保留当前权重和损失，缩小步长后再试两个方向。
            step /= 2
            direction = 0
            if step < min_step:
                print(f"下一步长 {step:g} 小于 {min_step:g}，停止搜索")
                break
            print(f"步长减半为 {step:g}，从 w={weight:.9g} 重新判断方向")
            continue

        # 只有试探成功才更新损失，保证打印的权重和损失相互对应。
        current_loss = update_loss
        sign = "正" if direction > 0 else "负"
        print(f"-- 方向为{sign}，当前权重 w={weight:.9g} 损失={current_loss:.6g}")
    else:
        print("达到 1000 轮上限，停止搜索")

    return weight

def train_gradient(x: float, target: float, weight: float, rate: float) -> float:

    for _ in range(1000):

        # 计算当前损失
        current_loss = loss(x, target, weight)

        # 计算当前导数（梯度）
        gradient = 2 * (predict(x, weight) - target) * x



        # 梯度足够小，停止训练
        if abs(gradient) < 0.000001:
            break

        # 先算走多远。abs() 取绝对值，距离只看梯度的大小。
        step = rate * abs(gradient)

        print(f"w={weight} 损失={current_loss:.4f} 梯度={gradient:.4f} step:{rate} * {abs(gradient):.4f} = {step:.6g}")

        # 再看往哪边走。梯度为零时，上面的停止条件已经生效。
        if gradient > 0:

            weight = weight - step  # 向左走，减小权重
            print(f"向左走，减小权重，新权重 w = {weight+step:.4f} - {step:.4f}= {weight:.9g} ")
        elif gradient < 0:
            weight = weight + step  # 向右走，增大权重
            print(f"向右走，增大权重，新权重 w = {weight-step:.4f} + {step:.4f}= {weight:.9g} ")
        print(f"===== ")
    return weight



def gradient_step(x: float, target: float, weight: float, rate: float) -> float:
    # 对 (x * weight - target) ** 2 关于 weight 求导。
    # Y = (xw-target)² w是变量的函数
    # Y' = 2x²w - 2x × target 对w求导
    gradient = 2 * (predict(x, weight) - target) * x
    return weight - rate * gradient


def demo_attention() -> None:
    # 简化为一个头、一个查询位置。分数和一维 value 都是手工给定的。
    scores = [0.0, 2.0, 0.0] # 手工给定的注意力分数，表示每个位置的重要性
    values = [1.0, 10.0, 3.0] # 手工给定的每个位置的值
    exps = [math.exp(score) for score in scores] # math.exp(score)e的score次方, 𝑒 = 2.718281828459045
    total = sum(exps)
    weights = [value / total for value in exps]  # 每个位置的注意力权重，等于 math.exp(score) 除以总和
    result = sum(w * v for w, v in zip(weights, values)) # 向量点积
    print("注意力权重", [round(w, 3) for w in weights])
    print(f"加权结果 {result:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="一个参数的训练实验")
    parser.add_argument("--step", type=float, default=0.1, help="初始试探步长，无法降低损失时减半")
    parser.add_argument("--target", type=float, default=6.0, help="目标值")
    args = parser.parse_args()
    if not math.isfinite(args.step) or args.step <= 0 or not math.isfinite(args.target):
        parser.error("步长必须为有限正数，目标值必须为有限数")

    x, start = 2.0, 5.0
    print("第一轮试探")
    for w in (start, start + args.step, start - args.step):
        print(f"w={w:g}  预测={predict(x, w):g}  损失={loss(x, args.target, w):.4f}")



    next_w = gradient_step(x, args.target, start, rate=0.1)

    print(f"从 w=5 做一次梯度更新（学习率 0.1） w={next_w:g}")

    demo_attention()



    # w = train(x, args.target, start, args.step)
    # print(f"搜索结束 w={w:.9g}  损失={loss(x, args.target, w):.6g}")
    # print(f"固定这个权重推理 x=7  预测={predict(7, w)}")

    w2 = train_gradient(x, args.target, start, args.step)
    print(f"w2 固定这个权重推理 x=7  预测={predict(7, w2)}")





if __name__ == "__main__":
    main()
