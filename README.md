# 手写数字识别 · Digit Recognition

在浏览器里手写一个 0–9 的数字，由 BP 神经网络（784 → 128 → 10，sigmoid + softmax）即时给出预测数字、置信度与完整概率分布。

- 纯静态页面，**没有后端**：C 语言训练好的权重（`models/mnist_model.bin`）原样打包进 `js/model.js`，`js/inference.js` 在浏览器里完成前向传播。
- 笔迹不会上传，识别在本机完成；单次推理约 0.5 ms。
- 支持的输入：鼠标、触控板、手写笔、手指。

## 本地运行

```powershell
python -m http.server 8321
# 打开 http://127.0.0.1:8321/
```

也可以直接双击 `index.html`（权重写在脚本里，`file://` 下同样可用）。

## 目录

| 路径 | 说明 |
| --- | --- |
| `index.html` | 页面结构 |
| `css/style.css` | 样式与响应式布局 |
| `js/model.js` | 网络权重（base64，自动生成，勿手改） |
| `js/inference.js` | 前向传播，与 `src/network.c` 等价 |
| `js/preprocess.js` | 笔迹裁剪、缩放、居中 → 28×28 灰度输入 |
| `js/app.js` | 画板、识别、记录等交互 |
| `art/` | 插画（WebP）与 SVG 装饰 |

## 精度

MNIST 测试集准确率约 98.7%；浏览器输出与原生 C 推理库的概率最大差异 5.4e-7。

> 封面插画为 AI 创作，仅作页面装饰。
