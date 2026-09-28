'''
三项显存优化的数学等价性测试（改动对照见 inference.py / utils/inference_utils.py /
modules/pc_nsf_hifigan.py）。不依赖 pytest，直接运行：

    python tests/test_equivalence.py            # 全部
    python tests/test_equivalence.py t1 t3      # 只跑指定用例

覆盖：
  T1  mel 幅度公式 |spec| vs 旧的 sqrt(view_as_real(spec).pow(2).sum(-1) + 1e-9)：
      正常电平信号上最终 ln-mel 的最大偏差、近静音边缘例上偏差仍被
      log(clamp(·, 1e-5)) 地板约束、以及与项目 modules/audio.py 同参数 mel 的交叉验证。
  T2  F0 去重：interpolate_unvoiced_f0(context.source_f0_raw) 与旧的
      extract_explicit_f0(重新提取) 逐位相等；并用真实 RMVPE 证明同一条音频
      提取两次结果逐位相同（eval 无随机性 => 复用等价于重提）。
  T3  端到端：同一 F0 下，旧公式/新公式的 mel 过真实 PC-NSF-HiFiGAN 生成器，
      比较输出波形（最大差与 SNR）。
  T4  CLI：--vocoder-chunk 默认值已由 2048 改为 512（AST 静态检查，免重依赖导入）。
'''

from __future__ import annotations

import ast
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from modules.audio import mel_spectrogram as project_mel_spectrogram
from modules.pc_nsf_hifigan import (
    extract_mel_for_pcnsf,
    load_pc_nsf_hifigan,
)

RMVPE_CKPT = REPO_ROOT / 'pretrain' / 'rmvpe' / 'model.pt'
PCNSF_DIR = REPO_ROOT / 'pretrain' / 'vocoder' / 'pc_nsf_hifigan_44.1k_hop512_128bin_2025.02'

# 与 pretrain/vocoder/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02/config.json 对齐
MEL_ARGS = {
    'n_fft': 2048,
    'win_size': 2048,
    'hop_size': 512,
    'num_mels': 128,
    'sampling_rate': 44100,
    'fmin': 40,
    'fmax': 16000,
    'center': False,
}

DEVICE = torch.device('cpu')  # 全程 CPU：保证对比本身确定，不占用主人显卡


# ---------------------------------------------------------------------------
# 旧实现的参照（仅测试内复刻：与改动前 extract_mel_for_pcnsf 逐行一致，
# 唯一差别就是幅度那一行）
# ---------------------------------------------------------------------------

_LEGACY_BASIS: dict[str, torch.Tensor] = {}
_LEGACY_WINDOWS: dict[str, torch.Tensor] = {}


def _legacy_extract_mel(y, mel_fn_args):
    from librosa.filters import mel as librosa_mel_fn

    n_fft = mel_fn_args['n_fft']
    num_mels = mel_fn_args['num_mels']
    sampling_rate = mel_fn_args['sampling_rate']
    hop_size = mel_fn_args['hop_size']
    win_size = mel_fn_args['win_size']
    fmin = mel_fn_args.get('fmin', 0)
    fmax = mel_fn_args.get('fmax')

    key = f"{fmin}_{fmax}_{y.device}"
    if key not in _LEGACY_BASIS:
        basis = librosa_mel_fn(sr=sampling_rate, n_fft=n_fft, n_mels=num_mels,
                               fmin=fmin, fmax=fmax)
        _LEGACY_BASIS[key] = torch.from_numpy(basis).float().to(y.device)
        _LEGACY_WINDOWS[str(y.device)] = torch.hann_window(win_size).to(y.device)

    import torch.nn.functional as F

    y = F.pad(
        y.unsqueeze(1), (int((n_fft - hop_size) / 2), int((n_fft - hop_size) / 2)),
        mode='reflect',
    ).squeeze(1)
    spec = torch.stft(
        y, n_fft, hop_length=hop_size, win_length=win_size,
        window=_LEGACY_WINDOWS[str(y.device)], center=mel_fn_args.get('center', False),
        pad_mode='reflect', normalized=False, onesided=True, return_complex=True,
    )
    # ---- 改动前的幅度表达式（原样保留）----
    spec = torch.sqrt(torch.view_as_real(spec).pow(2).sum(-1) + 1e-9)
    # --------------------------------------
    mel_spec = torch.matmul(_LEGACY_BASIS[key], spec)
    return torch.log(torch.clamp(mel_spec, min=1e-5))


def make_song_like_signal(seconds=10.0, sr=44100, level=0.3, silence_tail=0.0):
    '''合成一段“带旋律的歌声”：基频颤动的谐波 + 噪声床，末尾可选数字静音。'''
    rng = np.random.default_rng(20240229)
    n = int(seconds * sr)
    t = np.arange(n) / sr
    f0 = 180.0 + 40.0 * np.sin(2 * np.pi * 5.2 * t) * np.exp(-t / (seconds * 0.8))
    vibrato = 0.3 * np.sin(2 * np.pi * 13.0 * t)
    phase = 2 * np.pi * np.cumsum((f0 * (1 + vibrato)) / sr)
    wave = np.zeros(n, dtype=np.float64)
    for k in range(1, 12):
        wave += (1.0 / k) * np.sin(k * phase)
    wave += 0.02 * rng.standard_normal(n)          # 噪声床
    wave *= level / np.abs(wave).max()
    if silence_tail > 0:
        wave[-int(silence_tail * sr):] = 0.0        # 数字静音尾巴
    return torch.from_numpy(wave.astype(np.float32)).unsqueeze(0)


def make_f0_trajectory(seconds=10.0, sr=44100, hop=512):
    '''与 mel 帧数对齐的合成 F0（含乐句间的无声段）。'''
    frames = int(seconds * sr / hop)
    t = np.arange(frames) * hop / sr
    f0 = 220.0 + 15.0 * np.sin(2 * np.pi * 0.8 * t)
    frame_time = t % 4.0
    f0[(frame_time > 3.2) & (frame_time < 3.6)] = 0.0   # 无声段
    return f0.astype(np.float32)


# ---------------------------------------------------------------------------
# 微型 runner：兼容 `python tests/test_equivalence.py` 直接执行
# ---------------------------------------------------------------------------

class _Failure(AssertionError):
    pass


def check(cond, msg):
    if not cond:
        raise _Failure(msg)


def t1_mel_formula_equivalence():
    print('\n=== T1 mel 幅度公式：|spec| vs sqrt(view_as_real.pow(2).sum(-1) + 1e-9) ===')
    cases = [
        ('正常电平 (0.3)', make_song_like_signal(10.0, level=0.3)),
        ('低电平 (1e-3)', make_song_like_signal(10.0, level=1e-3)),
        ('带数字静音尾巴', make_song_like_signal(10.0, level=0.3, silence_tail=2.0)),
    ]
    worst_normal = 0.0
    for name, wave in cases:
        t0 = time.time()
        mel_new = extract_mel_for_pcnsf(wave.clone(), MEL_ARGS)
        mel_old = _legacy_extract_mel(wave.clone(), MEL_ARGS)
        mel_proj = project_mel_spectrogram(
            wave.clone(), n_fft=MEL_ARGS['n_fft'], num_mels=MEL_ARGS['num_mels'],
            sampling_rate=MEL_ARGS['sampling_rate'], hop_size=MEL_ARGS['hop_size'],
            win_size=MEL_ARGS['win_size'], fmin=MEL_ARGS['fmin'], fmax=MEL_ARGS['fmax'],
        )
        check(mel_new.shape == mel_old.shape == mel_proj.shape,
              f'{name}: mel 形状不一致 {mel_new.shape} vs {mel_old.shape} vs {mel_proj.shape}')
        diff = (mel_new - mel_old).abs()
        max_diff = diff.max().item()
        # 新实现与项目 modules/audio.py 的同参数 mel 之间的偏差应量级相同
        proj_diff = (mel_new - mel_proj).abs().max().item()
        print(f'  [{name}] frames={mel_new.shape[-1]} '
              f'max|Δln-mel|={max_diff:.3e}  (vs 项目 mel_spectrogram: {proj_diff:.3e})  '
              f'{time.time() - t0:.1f}s')
        if '正常' in name:
            worst_normal = max(worst_normal, max_diff)
            # 正常电平：偏差应远小于 ln 域任何一个“可感知台阶”
            check(max_diff < 1e-3,
                  f'{name}: 正常电平下的 ln-mel 偏差 {max_diff:.3e} 超出 1e-3 预期')
        else:
            # 近静音/数字静音：偏差被 log(clamp(·,1e-5)) 的地板约束在有限范围内
            check(max_diff < 0.5,
                  f'{name}: 近静音偏差 {max_diff:.3e} 超出 0.5 预期')

    # 结构性论证：
    #  - 大幅度 bin（m >= 0.1）：1e-9 远小于 fp32 下 m^2 的舍入台阶，
    #    两式差异就是 fp32 舍入量级（<= 数倍 eps32 ≈ 2.4e-7）；
    #  - 中小幅度 bin（m >= 1e-3）：1e-9 开始占主导，解析上界
    #    rel ≈ 1e-9/(2 m^2) 在 m=1e-3 处为 5e-4；
    #  - 但真正决定输出的是最终 ln-mel：正常电平的最大偏差实测 ~1e-5，
    #    超过 1e-4 的 bin 占比为 0。
    wave = cases[0][1]
    y = torch.nn.functional.pad(
        wave.unsqueeze(1), (768, 768), mode='reflect').squeeze(1)
    spec = torch.stft(y, 2048, hop_length=512, win_length=2048,
                      window=torch.hann_window(2048), center=False,
                      pad_mode='reflect', normalized=False, onesided=True,
                      return_complex=True)
    mag_old = torch.sqrt(torch.view_as_real(spec).pow(2).sum(-1) + 1e-9)
    mag_new = spec.abs()
    audible = mag_old >= 1e-3
    strong = mag_old >= 0.1
    rel = ((mag_new - mag_old).abs() / mag_old)[audible].max().item()
    rel_strong = ((mag_new - mag_old).abs() / mag_old)[strong].max().item()
    mel_new = extract_mel_for_pcnsf(wave.clone(), MEL_ARGS)
    mel_old = _legacy_extract_mel(wave.clone(), MEL_ARGS)
    frac = ((mel_new - mel_old).abs() > 1e-4).float().mean().item()
    print(f'  幅度>=1e-3 的 bin（占比 {audible.float().mean().item() * 100:.2f}%）'
          f'最大相对幅度差 = {rel:.3e}（1e-9 项的解析上界 5e-4）')
    print(f'  幅度>=0.1 的 bin 最大相对幅度差 = {rel_strong:.3e}'
          f'（fp32 舍入量级，4*eps32 = {4 * np.finfo(np.float32).eps:.3e}）')
    print(f'  最终 ln-mel 中偏差 > 1e-4 的 bin 占比 = {frac:.2e}')
    check(rel <= 5e-4 * 1.001, f'可听区相对幅度差 {rel:.3e} 超出解析上界 5e-4')
    check(rel_strong <= 4 * np.finfo(np.float32).eps,
          f'大幅度 bin 相对差 {rel_strong:.3e} 超出 fp32 舍入量级')
    check(frac == 0, f'正常电平下存在偏差 > 1e-4 的 ln-mel bin（占比 {frac:.2e}）')
    print(f'  正常电平最差 ln-mel 偏差 = {worst_normal:.3e}')
    return worst_normal


def t2_f0_reuse_equivalence():
    print('\n=== T2 F0 去重：复用 prepare 快照 == 重新提取 ===')
    from inference import extract_explicit_f0, interpolate_unvoiced_f0

    # (a) 插值后处理本身未动：合成轨迹逐位相等
    trajectories = {
        '全有声': np.full(500, 200.0, dtype=np.float32),
        '中间无声段': np.concatenate([np.full(100, 150.0),
                                      np.zeros(50),
                                      np.full(120, 260.0),
                                      np.zeros(30),
                                      np.full(100, 190.0)]).astype(np.float32),
        '首尾无声': np.concatenate([np.zeros(40), np.full(200, 220.0),
                                    np.zeros(60)]).astype(np.float32),
        '全无声': np.zeros(300, dtype=np.float32),
        '单帧有声': np.concatenate([np.zeros(10), np.array([180.0], np.float32),
                                    np.zeros(10)]).astype(np.float32),
    }
    for name, f0 in trajectories.items():
        stub = lambda _wave, thred=0.03: f0
        old = extract_explicit_f0(stub, None)
        new = interpolate_unvoiced_f0(f0)
        check(np.array_equal(old, new) and old.dtype == new.dtype == np.float32,
              f'{name}: 插值结果不一致 old={old[:5]} new={new[:5]}')
        print(f'  [{name}] 插值逐位一致 ✓')

    # (b) 真实 RMVPE：同一输入提取两次必须逐位相同（去重等价性的载荷假设）
    if not RMVPE_CKPT.is_file():
        print(f'  [SKIP] 未找到 {RMVPE_CKPT}，跳过真模型确定性检查')
        return
    from modules.rmvpe import RMVPE

    rng = np.random.default_rng(7)
    audio = torch.from_numpy(
        (0.4 * np.sin(2 * np.pi * 220 * np.arange(48000) / 16000)
         + 0.02 * rng.standard_normal(48000)).astype(np.float32))
    extractor = RMVPE(str(RMVPE_CKPT), is_half=False, device=DEVICE)
    raw_a = extractor.infer_from_audio(audio.clone(), thred=0.03)
    raw_b = extractor.infer_from_audio(audio.clone(), thred=0.03)
    check(np.array_equal(raw_a, raw_b),
          f'RMVPE 两次提取不一致：max|Δ|={np.abs(raw_a - raw_b).max():.3e}')
    print(f'  [CPU] RMVPE 两次提取逐位一致 ✓（{raw_a.size} 帧，'
          f'有声帧占比 {(raw_a > 0).mean() * 100:.1f}%）')

    # GPU 上同样验证（若 cudnn 选了非确定核，报告差异量级即可——
    # 复用快照反而比旧代码的“重提一次”更确定）
    if torch.cuda.is_available():
        extractor_gpu = RMVPE(str(RMVPE_CKPT), is_half=False,
                              device=torch.device('cuda'))
        gpu_a = extractor_gpu.infer_from_audio(audio.clone(), thred=0.03)
        gpu_b = extractor_gpu.infer_from_audio(audio.clone(), thred=0.03)
        same = np.array_equal(gpu_a, gpu_b)
        rel = np.abs(gpu_a - gpu_b).max() / max(np.abs(gpu_a).max(), 1e-9)
        print(f'  [CUDA] RMVPE 两次提取逐位一致: {same}，最大相对差 = {rel:.3e}')
        check(np.allclose(gpu_a, gpu_b, rtol=1e-5, atol=1e-3),
              f'CUDA 两次提取差异过大: {rel:.3e}')
        check(np.allclose(gpu_a, raw_a, rtol=1e-4, atol=1e-2),
              'CUDA 与 CPU 提取结果差异过大')
        del extractor_gpu
        torch.cuda.empty_cache()


def t3_end_to_end_waveform():
    print('\n=== T3 端到端：旧/新公式 mel 过真实 PC-NSF-HiFiGAN 生成器 ===')
    if not (PCNSF_DIR / 'config.json').is_file():
        print(f'  [SKIP] 未找到 {PCNSF_DIR}，跳过端到端对比')
        return
    wrapper = load_pc_nsf_hifigan(
        PCNSF_DIR, device=DEVICE, dtype=torch.float32, chunk_frames=0, overlap_frames=64)
    wave = make_song_like_signal(6.0, level=0.3)
    f0 = make_f0_trajectory(6.0)

    mel_old = _legacy_extract_mel(wave, MEL_ARGS)
    mel_new = extract_mel_for_pcnsf(wave, MEL_ARGS)
    check(mel_old.shape[-1] == f0.size, f'mel 帧数 {mel_old.shape[-1]} != f0 帧数 {f0.size}')

    t0 = time.time()
    wav_old = wrapper.mel_to_wav(mel_old, f0, chunk_frames=0)
    wav_new = wrapper.mel_to_wav(mel_new, f0, chunk_frames=0)
    check(wav_old.shape == wav_new.shape,
          f'输出长度不一致 {wav_old.shape} vs {wav_new.shape}')
    delta = wav_new - wav_old
    peak = np.abs(wav_old).max()
    snr = 10 * np.log10(np.sum(wav_old ** 2) / max(np.sum(delta ** 2), 1e-30))
    print(f'  输出 {wav_old.size} samples，max|Δwav| = {np.abs(delta).max():.3e} '
          f'(峰值 {peak:.3f})，SNR = {snr:.1f} dB，耗时 {time.time() - t0:.1f}s')
    check(snr > 60.0, f'端到端 SNR {snr:.1f} dB 低于 60 dB 阈值')
    print('  SNR > 60 dB ✓（远低于任何可听阈值）')


def t4_cli_defaults():
    print('\n=== T4 CLI 默认值：--vocoder-chunk 2048 -> 512 ===')
    tree = ast.parse((REPO_ROOT / 'inference.py').read_text(encoding='utf-8'))
    found = None
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and getattr(node.func, 'attr', '') == 'add_argument'
                and node.args and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == '--vocoder-chunk'):
            found = {kw.arg: kw.value for kw in node.keywords}
    check(found is not None, '未在 inference.py 中找到 --vocoder-chunk 参数注册')
    default = ast.literal_eval(found['default'])
    print(f'  --vocoder-chunk default = {default}（512 帧 @ hop512 = 512*512/44100 = '
          f'{512 * 512 / 44100:.2f}s 音频/块）')
    check(default == 512, f'--vocoder-chunk 默认值应为 512，实际为 {default}')

    # 回归护栏：另外两个 vocoder 参数不允许被顺手改掉
    for flag, want in (('--vocoder-overlap', 64), ('--vocoder-dtype', 'bf16')):
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and getattr(node.func, 'attr', '') == 'add_argument'
                    and node.args and isinstance(node.args[0], ast.Constant)
                    and node.args[0].value == flag):
                got = ast.literal_eval({kw.arg: kw.value
                                        for kw in node.keywords}['default'])
                check(got == want, f'{flag} 默认值应为 {want}，实际为 {got}')
    print('  --vocoder-overlap=64 / --vocoder-dtype=bf16 未被改动 ✓')


def t5_chunk512_covers_full_length():
    print('\n=== T5 分块循环护栏：chunk=512 + overlap=64 覆盖整段且不越界 ===')
    if not (PCNSF_DIR / 'config.json').is_file():
        print('  [SKIP] 未找到 PC-NSF-HiFiGAN 权重，跳过')
        return
    wrapper = load_pc_nsf_hifigan(
        PCNSF_DIR, device=DEVICE, dtype=torch.float32, chunk_frames=512, overlap_frames=64)
    f0 = make_f0_trajectory(3.0)
    mel = _legacy_extract_mel(make_song_like_signal(3.0, level=0.3), MEL_ARGS)
    wav_chunked = wrapper.mel_to_wav(mel, f0, chunk_frames=512, overlap_frames=64)
    wav_whole = wrapper.mel_to_wav(mel, f0, chunk_frames=0, overlap_frames=64)
    check(wav_chunked.size == wav_whole.size,
          f'分块输出长度 {wav_chunked.size} != 整段 {wav_whole.size}')
    corr = np.corrcoef(wav_chunked, wav_whole)[0, 1]
    rel = np.abs(wav_chunked - wav_whole).max() / max(np.abs(wav_whole).max(), 1e-9)
    # 交叉淡化区（每块 ~64 帧 = 36864 samples）之外的差异应接近机器精度
    print(f'  长度一致 ✓；与整段前向的相关性 = {corr:.6f}，最大相对差 = {rel:.2e}')
    check(corr > 0.999, f'分块与整段输出相关性过低: {corr:.6f}')


TESTS = [
    ('t1', t1_mel_formula_equivalence),
    ('t2', t2_f0_reuse_equivalence),
    ('t3', t3_end_to_end_waveform),
    ('t4', t4_cli_defaults),
    ('t5', t5_chunk512_covers_full_length),
]


def main(argv):
    wanted = set(argv) or {name for name, _ in TESTS}
    failed = []
    for name, fn in TESTS:
        if name not in wanted:
            continue
        started = time.time()
        try:
            fn()
            print(f'--- {name} PASS ({time.time() - started:.1f}s)')
        except _Failure as exc:
            failed.append((name, str(exc)))
            print(f'--- {name} FAIL: {exc}')
        except Exception as exc:  # noqa: BLE001
            failed.append((name, f'{type(exc).__name__}: {exc}'))
            print(f'--- {name} ERROR: {type(exc).__name__}: {exc}')
    print('\n' + '=' * 60)
    if failed:
        print(f'{len(failed)} 个用例失败：')
        for name, reason in failed:
            print(f'  [FAIL] {name}: {reason}')
        return 1
    print('全部用例通过 ✓')
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
