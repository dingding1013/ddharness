# 训练数据
x = 2
target = 6


# 定义模型
def model(x, weight):
    # 2 * weight = 6
    # 所以理想情况下 weight 应该等于 3
    return x * weight


# 定义损失函数
def calculate_loss(weight):
    prediction = model(x, weight)
    # prediction x * weight
    # (prediction - 6)* (prediction - 6) 就是平方误差
    # 误差越小，说明预测越接近目标值
    # 我们的目标就是通过调整 weight 来最小化这个损失函数
    return (prediction - target) ** 2


def main() -> None:
    # 每次训练都从初始权重开始
    weight = 5.0

    # 开始训练
    for i in range(1000):

        # 计算当前损失
        loss = calculate_loss(weight)

        # 尝试两个调整方向
        loss_add = calculate_loss(weight + 0.1)
        loss_sub = calculate_loss(weight - 0.1)

        # 更新参数
        if loss_add < loss:
            weight = weight + 0.1
        elif loss_sub < loss:
            weight = weight - 0.1
        else:
            print("训练结束")
            break

        # 计算更新后的结果
        prediction = model(x, weight)
        new_loss = calculate_loss(weight)

        print(
            f"第{i+1}次训练 "
            f"参数={weight:.2f} "
            f"预测={prediction:.2f} "
            f"损失={new_loss:.4f}"
        )


# 直接运行这个文件时开始训练，导入模块时跳过。
if __name__ == "__main__":
    main()
