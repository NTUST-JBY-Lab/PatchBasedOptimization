# pbo_texture：Patch-Based Optimization 貼圖（C++）

實作 Bi, Kalantari, Ramamoorthi, *Patch-Based Optimization for Image-Based Texture Mapping*（SIGGRAPH 2017）。
輸入一組已校正的照片（MVS-Texturing `.cam` 格式）與一個 mesh，輸出貼好圖的 OBJ + MTL + PNG 貼圖。

```
pbo_texture <scene folder> <in mesh> <out prefix> [options]
```

- `<scene folder>`：`<名稱>.cam` 與 `<名稱>.<影像副檔名>` 成對（例如 `1.png.cam` + `1.png.tif`）。
- `<in mesh>`：`.ply`（ASCII / binary）或 `.obj`，多邊形會自動切成三角形。
- `<out prefix>`：例如 `out/scene` 會寫出 `out/scene.obj`、`out/scene.mtl`、`out/scene_material0000_map_Kd.png`（UV atlas 超過一張時會有多張）。

## 常用選項

| 選項 | 預設 | 說明 |
|---|---|---|
| `--occlusion depth\|backface\|none` | `depth` | 把一個表面點投影到其他視角時怎麼判斷看不看得到。`depth`：背面剔除 + 深度圖（z-buffer）測試；`backface`：只做背面剔除；`none`：不做任何遮擋處理（論文沒寫） |
| `--depth-tolerance` | 0.02 | 深度測試的相對容許誤差 |
| `--max-image-size` | 0（不縮） | 把照片縮到長邊不超過這個值，用來省時間與記憶體 |
| `--lambda` | 3 | 一致性項權重（論文是 0.1，這裡改成 3，原因見「和論文不同」第 6 點與「參數說明：λ」） |
| `--alpha` | 2 | coherence 權重（論文值） |
| `--patch-size` | 7 | patch 邊長 |
| `--scales` / `--coarsest` | 10 / 64 | 金字塔層數、最粗層短邊 |
| `--iters` / `--iters-step` | 50 / 5 | 最粗層迭代次數、每細一層少幾次 |
| `--search-window` | 0.1 | PatchMatch 搜尋視窗邊長 = 這個值 × √(w·h) |
| `--device auto\|cpu\|cuda\|cuda-emulate` | `auto` | 最佳化在哪裡跑。`auto`：有 CUDA 版且偵測到 NVIDIA 顯卡就用 GPU，否則用 CPU；`cuda`：一定用 GPU，沒有就報錯；`cuda-emulate`：在 CPU 上跑 GPU 版的演算法（測試用，比 `cpu` 慢）。見「GPU（CUDA）版本」 |
| `--gpu-pm-passes` | 4 | GPU 版每次 PatchMatch 的平行傳播次數（步長 8、4、2、1） |
| `--neighbors K` | 0（全部） | 一致性只用重疊最多的 K 個視角，可大幅省時間 |
| `--weight-distance-ref` | 0（自動） | w = cos²θ / (d/d_ref)² 的距離單位；0 = 相機到表面距離的中位數 |
| `--texture-size` | 4096 | UV atlas 解析度 |
| `--baseline` | 關 | 不做最佳化，直接加權混合原照片（對照組） |
| `--keep-black-border` | 關 | 預設會把照片中「碰到邊界的純黑區域」與 alpha = 0 的像素當成無效（去畸變 / 裁切留下的黑邊）；加這個旗標則把它們當顏色用 |
| `--vertex-colors` | 關 | 另外輸出論文原本的 per-vertex color：`<prefix>_vertex_colors.ply` |
| `--debug-dir` | 無 | 輸出每個視角最細層的 S / T / M / 混合結果 |
| `--threads`、`--seed` | | OpenMP 執行緒數、亂數種子 |
| `--pm-iters` | 1 | CPU 版每次 PatchMatch 的掃描次數 |

另外附一個檢查用的小工具：

```
pbo_render <textured.obj> <scene folder> <out dir> [--max-image-size N] [--views a,b]
```

從每個 `.cam` 視角把貼好圖的模型畫出來，輸出 `<名稱>_render.png` 與 `<名稱>_compare.jpg`（照片 | 渲染 | 差異×4），並印出只算「模型有蓋到且照片有效」像素的 PSNR。

`tools/perturb_cams.py`：複製一個 scene 資料夾並對每台相機加隨機旋轉與位移（測試用，不改原資料夾）。

`tools/scale_scene.py`：把 mesh 頂點和每台相機的 t 一起乘上同一倍率，產生縮放後的場景（`--images link|copy|none` 決定照片要連結、複製或不放）。例：`python tools/scale_scene.py 10 out_s10 --mesh original_mesh.ply --scene images`

## 在 Windows 上建置（vcpkg manifest）

需要 Visual Studio 2022（含 C++ 桌面開發）、CMake ≥ 3.21、git、vcpkg。

```bat
git clone https://github.com/microsoft/vcpkg C:\vcpkg
C:\vcpkg\bootstrap-vcpkg.bat
git clone https://github.com/NTUST-JBY-Lab/PatchBasedOptimization
cd PatchBasedOptimization
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 ^
  -DCMAKE_TOOLCHAIN_FILE=C:/vcpkg/scripts/buildsystems/vcpkg.cmake -DVCPKG_TARGET_TRIPLET=x64-windows
cmake --build build --config Release
build\Release\pbo_texture.exe D:\data\images D:\data\original_mesh.ply D:\out\scene --max-image-size 1280
```

- 套件由 `vcpkg.json` 管理：OpenCV（core / imgproc / imgcodecs，含 TIFF/PNG/JPEG）、Embree 4（光線投射、深度圖）、Eigen3、happly（PLY）、tinyobjloader（OBJ）、CLI11（命令列）。
- xatlas（UV 展開）不在 vcpkg 裡，CMake 用 FetchContent 從 GitHub 固定 commit 抓。
- PatchMatch 與 BDS 投票沒有現成的 vcpkg 套件，是自己寫的（CPU 版 `src/patchmatch.cpp`，GPU 版 `src/pbo_kernels.h`、`src/pbo_cuda.cu`）。
- 執行檔帶 UTF-8 manifest，路徑可以有中文。
- 第一次 vcpkg 會從原始碼編 OpenCV 與 Embree，需要一段時間。

### 加上 GPU（CUDA）支援

先安裝 NVIDIA 的 [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads)（12.x，安裝時勾選 Visual Studio integration），再照上面的指令重新執行 `cmake -S . -B build ...`。CMake 找到 CUDA 時會印出 `pbo: CUDA backend enabled`，找不到就印 `building the CPU version only`，照樣編出 CPU 版。已經建過的 `build` 資料夾要先刪掉再設定一次，CMake 才會重新找 CUDA。

- 預設替每一代顯卡都編一份（`all-major`），比較久；只要自己的顯卡，可以加 `-DCMAKE_CUDA_ARCHITECTURES=86`（換成你顯卡的 compute capability，例如 RTX 30 系列是 86、RTX 40 系列是 89）。
- 不想編 CUDA 版：`-DPBO_WITH_CUDA=OFF`。
- 執行時會印出 `device: cuda (顯卡名稱, 記憶體)`，確認真的用到 GPU。

Linux 也可以直接用系統套件：`apt install libopencv-dev libembree-dev libeigen3-dev libcli11-dev libtinyobjloader-dev`，happly 只有一個標頭檔，用 `-DHAPPLY_INCLUDE_DIR=<happly 資料夾>` 指定。

## GPU（CUDA）版本

`--device cuda` 把每一層金字塔的所有迭代（PatchMatch、BDS 投票、一致性項、M 的重建）搬到 GPU 上，一個像素一個執行緒。深度圖（Embree）、金字塔縮放與 UV 展開（xatlas）仍在 CPU 上，所以 UV 展開那約 1 分鐘不會變快。

GPU 版的演算法和 CPU 版有兩點不同，因為 CPU 版的掃描線 PatchMatch 是一個像素接一個像素做，沒辦法平行：

1. **PatchMatch**：改成平行的「跳躍傳播」：每個像素同時看上下左右距離 8、4、2、1 的鄰居的配對（`--gpu-pm-passes` 控制幾次），再做原本的隨機搜尋。
2. **投票**：completeness 用 atomic add 累加，coherence 改成每個像素自己收集。加總的結果相同，只有浮點數加法的順序不同。

在 CPU 上模擬 GPU 版（`--device cuda-emulate`，小擾動相機、640 px、`--neighbors 8`）：PSNR 20.63 dB，CPU 版 20.52 dB；兩者渲染結果逐像素平均差 1.4/255，λ 從 0 變成 3 的差異約 5.3/255。比較圖見 `results/06_cpu_vs_gpu_algorithm.jpg`。

**還沒在真的 GPU 上跑過**（開發環境沒有顯卡）：CUDA 程式已用 nvcc 12.0 編譯通過，kernel 和模擬版用的是同一份程式碼（`src/pbo_kernels.h`），但速度和實際結果要在有 NVIDIA 顯卡的電腦上確認。建議第一次用時跑一次 `--device cpu` 和 `--device cuda` 比對。

GPU 記憶體：每個視角每個像素約 92 bytes（S、T、M、位置、法向量、深度、兩組 NNF），全部視角同時放在 GPU 上。30 張照片時大約：640 px 0.7 GB、1280 px 2.6 GB、原尺寸 2560×1440 10 GB。不夠時會顯示錯誤並建議降低 `--max-image-size`。

## 約定與假設

- `.cam`：第一行 `tx ty tz R00 … R22`（世界 → 相機：x_cam = R·X + t），第二行 `f d0 d1 paspect ppx ppy`。相機看向 +z，影像 x 向右、y 向下。
- 內參照 MVE 的 `fill_calibration`：f 以 max(w, h) 正規化；橫向影像 fx = f·w、fy = fx·paspect；直向 fy = f·h、fx = f·h / paspect；cx = ppx·w、cy = ppy·h。
- 像素座標連續，影像左上角是 (0, 0)，像素 (ix, iy) 的中心在 (ix + 0.5, iy + 0.5)。
- 畸變：只有 d0 ≠ 0 時用 VisualSFM 模型，否則用 Bundler 模型（d0, d1），和 MVS-Texturing 一樣。載入時就去畸變。
- mesh 的面朝向不影響結果：每個視角都把法向翻到朝向自己的那一側；輸出前整個 mesh 的法向會統一成朝向相機。

## 和論文不同或論文沒寫的地方

1. **遮擋**：論文沒說。預設 `depth`（每層為每個視角用 Embree 算深度圖，投影過去要和深度圖吻合）。
2. **權重 w = cos²θ/d² 的單位**：論文的 d 是公尺（RealSense 近距離掃描）。SfM 的座標單位任意，直接用會讓 λ·w 大小完全取決於座標尺度，所以把 d 除以「相機到表面距離的中位數」。這等於把 λ 換算到「典型距離時 w ≈ cos²θ」的尺度。
3. **輸出格式**：論文輸出 per-vertex color；這裡用 xatlas 做 UV atlas，每個 texel 對所有看得到它的視角的最細層 T_i 做加權平均（權重 w），沒被任何視角看到的 texel 用 push-pull 補色。per-vertex 版本可用 `--vertex-colors` 另外輸出。
4. **無效像素**：照片中 alpha = 0、或碰到影像邊界的純黑區域，視為「這個視角沒看到」。測試資料的照片下方約 300 列和左側 30 行是黑邊，不處理的話會把黑色塗到模型上。
5. **一致性項**：Σ_k M_k / N 的 N 取「實際看得到該點的視角數」。
6. **λ 預設值**：論文是 0.1，這裡預設 3。因為第 2 點把 w 正規化成約 cos²θ，論文的 0.1 在這個尺度下幾乎沒有作用（結果和純混合一樣）；3 是測試資料上最清楚的值，而且在任何場景尺度下都一樣適用。

## 參數說明：λ

依論文 Eq. 9，T_i 的投票分母是 U/L + αV/L + λ·w_i，前兩項約為 1 + α = 3，第三項在本實作的權重尺度下約 0.05–0.1。也就是說用論文的 λ = 0.1 時，一致性項對 T 的拉力很小，T 幾乎等於原照片 S（測試資料上 |T−S| 平均只有 0.2/255），結果和純混合一樣。論文的 w 用公尺計算、拍攝距離約 0.5–1 m，w 本身就比 1 大好幾倍，所以論文的 λ = 0.1 實際上等同這裡較大的 λ。測試資料上 `--lambda 3` 效果最好：T 會真的被拉齊，貼圖明顯變清楚；λ = 10 開始偏糊。因此預設值改成 3（論文是 0.1）。要照論文跑，加 `--lambda 0.1`；要連權重也照論文，再加 `--weight-distance-ref 1`。

### λ 和場景尺度

w = cos²θ/d² 跟距離平方成反比，所以模型和相機一起放大 s 倍時，論文原本的 w 會縮小成 1/s²，要得到同樣的結果 λ 必須跟著乘 s²。本實作預設把 w 乘上 d_ref²（d_ref = 相機到表面距離的中位數，`--weight-distance-ref 0`），這樣 w 沒有單位，同一個 λ 在任何尺度都給一樣的結果。要用論文原本的 w，設 `--weight-distance-ref 1`。

實測（小擾動相機、640 px、`--neighbors 8`，模型頂點和相機 t 一起乘 s，旋轉與內參不變，用 `tools/scale_scene.py` 產生）：

| 權重 | λ | s=0.1 | s=1 | s=10 |
|---|---|---|---|---|
| 預設（距離正規化） | 3 | 20.52 dB | 20.52 dB | 20.53 dB |
| 論文原始 w | 1256·s²（12.6 / 1256 / 125600） | 20.52 dB | 20.52 dB | 20.53 dB |
| 論文原始 w | 固定 1256 | 14.22 dB（整片糊掉） | 20.52 dB | 20.16 dB（等於沒優化） |
| 論文原始 w | 固定 0.1（論文值） | 20.15 dB（等於沒優化） | | |

同一列不同尺度的渲染結果，逐像素平均差異不到 1/255（浮點誤差）；λ 從 0 變到 3 的差異約 5/255。比較圖見 `results/05_lambda_vs_scene_scale.jpg`。

## 測試結果（Jby 提供的 OpenSfM 測試資料，30 張照片、19.9 萬面）

機器：4 核心 CPU、無 GPU。評估方式：用**原本的**相機把貼好圖的模型渲染回去，和照片比 PSNR（只算模型有蓋到、照片有效的像素；30 張平均）。PBO 會改寫照片內容，PSNR 只能當參考，清晰度請看 `results/` 的比較圖。

| 情境（640 px） | 純混合 `--baseline` | PBO λ=0.1（論文） | PBO λ=3 |
|---|---|---|---|
| 原本相機 | 24.09 dB | 24.14 dB | 23.80 dB（畫面略清楚） |
| 小擾動（旋轉 σ=0.3°、位置 σ=0.05） | 20.16 dB | 20.17 dB | 20.32 dB（明顯變清楚） |
| 大擾動（旋轉 σ=1°、位置 σ=0.2） | 17.31 dB | 17.32 dB | 17.58 dB（重影大幅減少） |

遮擋處理（原本相機、純混合）：`depth` 24.09 dB、`backface` 21.73 dB、`none` 20.53 dB。關掉深度測試時，高樓立面會被投到街道和隔壁屋頂上（見 `results/03_occlusion_modes_640.jpg`）。

執行時間：
- 640 px、30 張全用：PBO 約 3 分鐘 + UV atlas 1 分鐘，總共約 4 分鐘；純混合約 1 分鐘。
- 1280 px、`--neighbors 8`：PBO 4 分 20 秒，總共 5 分 19 秒。
- 全解析度（2560×1440）沒有跑，估計比 1280 再慢 4 倍以上，記憶體約 10 GB。

比較圖（`results/`）：
- `01_small_cam_perturbation_1280.jpg`：照片 | 純混合 | PBO λ=3（小擾動，1280 px）
- `02_large_cam_perturbation_640.jpg`：同上，大擾動
- `03_occlusion_modes_640.jpg`：三種遮擋模式
- `04_original_cams_top_view_geometry_error.jpg`：原本相機下，正上方視角的高樓位置錯開約 80 px（640 px 時），是 mesh 幾何誤差造成，超出 PBO 搜尋範圍，修不回來
- `05_lambda_vs_scene_scale.jpg`：0.1、1、10 倍尺度下不同 λ 的結果（同一視角局部放大）
- `06_cpu_vs_gpu_algorithm.jpg`：CPU 版與 GPU 版演算法（在 CPU 上模擬）的結果

## 已知限制

- 純 CPU（OpenMP 平行化）。2560×1440、30 張全解析度約需每張 300 MB 記憶體，時間也長；建議先用 `--max-image-size 1280` 與 `--neighbors 8`。
- xatlas 對 20 萬面約需 1 分鐘（單一最大固定成本）。
- PatchMatch 搜尋視窗照論文是 0.1·√(w·h)，錯位比這大時（例如幾何誤差很大的高樓）無法修正。
- 沒有曝光 / 白平衡補償（論文也沒有）。
