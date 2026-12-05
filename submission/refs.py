"""Reference list shared by the poster and the write-up (numbering is the same in both).

Text uses a small HTML subset (&uuml; etc.) for reportlab; make_latex.py converts it to LaTeX.
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
TEAM = json.load(open(os.path.join(HERE, "team.json")))

REFS = [
    ("sdxl", "D. Podell, Z. English, K. Lacey, A. Blattmann, T. Dockhorn, J. M&uuml;ller, J. Penna, R. Rombach. "
             "SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis. arXiv:2307.01952, 2023. "
             "Model: stabilityai/stable-diffusion-xl-base-1.0 (Hugging Face, CreativeML Open RAIL++-M)."),
    ("ldm", "R. Rombach, A. Blattmann, D. Lorenz, P. Esser, B. Ommer. High-Resolution Image Synthesis with Latent "
            "Diffusion Models. CVPR 2022."),
    ("controlnet", "L. Zhang, A. Rao, M. Agrawala. Adding Conditional Control to Text-to-Image Diffusion Models. ICCV 2023."),
    ("teamcn", "Team-trained line/sketch ControlNet for SDXL (this team): https://github.com/selim-hk/sdxl-line-sketch-controlnet, "
               "release used: commit f198951, checkpoint step-003459 (weights SHA-256 fb0e3723...); included in our "
               "repository as controlnet/ (weights, training code, data manifests)."),
    ("multidiff", "O. Bar-Tal, L. Yariv, Y. Lipman, T. Dekel. MultiDiffusion: Fusing Diffusion Paths for Controlled "
                  "Image Generation. ICML 2023."),
    ("sdedit", "C. Meng, Y. He, Y. Song, J. Song, J. Wu, J.-Y. Zhu, S. Ermon. SDEdit: Guided Image Synthesis and "
               "Editing with Stochastic Differential Equations. ICLR 2022."),
    ("openimages", "A. Kuznetsova et al. The Open Images Dataset V4. International Journal of Computer Vision 128:1956-1981, "
                   "2020. Training photos: Open Images V7 train split, per-image CC BY 2.0: "
                   "https://storage.googleapis.com/openimages/web/index.html."),
    ("diffusers", "P. von Platen et al. Diffusers: State-of-the-art diffusion models. https://github.com/huggingface/diffusers, 2022."),
    ("meeus", "J. Meeus. Astronomical Algorithms, 2nd ed. Willmann-Bell, 1998; NOAA Solar Calculator, "
              "https://gml.noaa.gov/grad/solcalc."),
    ("kasten", "F. Kasten, A. T. Young. Revised optical air mass tables and approximation formula. Applied Optics "
               "28(22):4735-4738, 1989."),
    ("meinel", "A. B. Meinel, M. P. Meinel. Applied Solar Energy: An Introduction. Addison-Wesley, 1976."),
    ("hart", "J. C. Hart. Sphere tracing: a geometric method for the antialiased ray tracing of implicit surfaces. "
             "The Visual Computer 12(10):527-545, 1996."),
    ("goral", "C. M. Goral, K. E. Torrance, D. P. Greenberg, B. Battaile. Modeling the interaction of light between "
              "diffuse surfaces. SIGGRAPH 1984."),
    ("hg", "L. G. Henyey, J. L. Greenstein. Diffuse radiation in the Galaxy. The Astrophysical Journal 93:70-83, 1941."),
    ("walter", "B. Walter, S. R. Marschner, H. Li, K. E. Torrance. Microfacet Models for Refraction through Rough "
               "Surfaces. Eurographics Symposium on Rendering 2007."),
    ("schlick", "C. Schlick. An Inexpensive BRDF Model for Physically-based Rendering. Computer Graphics Forum "
                "13(3):233-246, 1994."),
    ("larson", "G. W. Larson, H. Rushmeier, C. Piatko. A visibility matching tone reproduction operator for high dynamic "
               "range scenes. IEEE Transactions on Visualization and Computer Graphics 3(4):291-306, 1997."),
    ("canny", "J. Canny. A Computational Approach to Edge Detection. IEEE TPAMI 8(6):679-698, 1986."),
    ("ilvr", "J. Choi, S. Kim, Y. Jeong, Y. Gwon, S. Yoon. ILVR: Conditioning Method for Denoising Diffusion "
             "Probabilistic Models. ICCV 2021."),
    ("zhangsuen", "T. Y. Zhang, C. Y. Suen. A fast parallel algorithm for thinning digital patterns. Communications "
                  "of the ACM 27(3):236-239, 1984."),
    ("pytorch", "A. Paszke et al. PyTorch: An Imperative Style, High-Performance Deep Learning Library. NeurIPS 2019."),
    ("numpy", "C. R. Harris et al. Array programming with NumPy. Nature 585:357-362, 2020."),
    ("scipy", "P. Virtanen et al. SciPy 1.0: fundamental algorithms for scientific computing in Python. Nature "
              "Methods 17:261-272, 2020."),
    ("skimage", "S. van der Walt et al. scikit-image: image processing in Python. PeerJ 2:e453, 2014."),
    ("opencv", "G. Bradski. The OpenCV Library. Dr. Dobb's Journal of Software Tools, 2000."),
    ("tools", "PyEphem (https://rhodesmill.org/pyephem), used to compare the 2026 full moons; ModernGL "
              "(https://github.com/moderngl/moderngl), used for the headless viewer check; WebGL 2.0 (Khronos Group)."),
    ("livinglight", "Living Light, the team's base project and this KAIST version: "
                    "https://github.com/kemelbaymariyam/living-light (KAIST version: commit af403b6, merged as 63a4fe5); "
                    "fork: https://github.com/ab-rin/living-light."),
    ("narratives", "J. Pont-Tuset, J. Uijlings, S. Changpinyo, R. Soricut, V. Ferrari. Connecting Vision and Language "
                   "with Localized Narratives. ECCV 2020. Captions used for ControlNet training (CC BY 4.0): "
                   "https://google.github.io/localized-narratives/."),
    ("claude", "Anthropic. Claude Code (AI coding assistant), https://claude.com/claude-code. Used to write and debug code "
               "and documentation; see Section 4.1."),
    ("xdog", "H. Winnem&ouml;ller, J. E. Kyprianidis, S. C. Olsen. XDoG: An eXtended difference-of-Gaussians compendium "
             "including advanced image stylization. Computers &amp; Graphics 36(6):740-753, 2012."),
    ("t2iadapter", "C. Mou, X. Wang, L. Xie, Y. Wu, J. Zhang, Z. Qi, Y. Shan, X. Qie. T2I-Adapter: Learning Adapters to Dig "
                   "out More Controllable Ability for Text-to-Image Diffusion Models. AAAI 2024 (arXiv:2302.08453, 2023)."),
    ("dettmers", "T. Dettmers, M. Lewis, S. Shleifer, L. Zettlemoyer. 8-bit Optimizers via Block-wise Quantization. ICLR 2022."),
    ("wallace", "J. R. Wallace, K. A. Elmquist, E. A. Haines. A ray tracing algorithm for progressive radiosity. "
                "SIGGRAPH 1989."),
    ("music", "K. MacLeod. Gregorian Chant. incompetech.com, licensed CC BY 3.0 (creativecommons.org/licenses/by/3.0/); "
              "via Wikimedia Commons, https://commons.wikimedia.org/wiki/File:KevinMacLeod_-_Gregorian_Chant.ogg. "
              "Music of the film's music version only (24 s excerpt, loudness-normalised, with fades)."),
    ("software", "Other software: imageio and imageio-ffmpeg with FFmpeg/libx264 (H.264 encoding of the films); Matplotlib "
                 "(figures); ReportLab (poster); TeX Live / pdfLaTeX (this write-up)."),
    ("wikimedia", "Wikimedia Commons (https://commons.wikimedia.org): 92 photos used to train checkpoint A, the starting "
                  "checkpoint of the team ControlNet. License: CC BY 2.5, 3.0 or 4.0 per photo; the captions are the photos' "
                  "own file titles, licensed CC BY-SA 4.0."),
]
IDX = {k: i + 1 for i, (k, _) in enumerate(REFS)}


def c(*keys):
    """Citation string, e.g. c('sdxl','controlnet') -> '[1, 3]'."""
    return "[" + ", ".join(str(IDX[k]) for k in keys) + "]"
