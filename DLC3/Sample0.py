from pathlib import Path
import os
import time
import deeplabcut

def run_superanimal_inference():
    # ==============================
    # 1. KULLANICI AYARLARI
    # ==============================
    relative_video_path = Path("videos/deer.mp4")

    superanimal_name = "superanimal_quadruped"
    model_name = "hrnet_w32"
    detector_name = "fasterrcnn_resnet50_fpn_v2"
    pcutoff = 0.15
    scale_list = []

    # ==============================
    # 2. VIDEO YOLUNU HAZIRLA
    # ==============================
    video_path = relative_video_path.resolve()

    if not video_path.exists():
        raise FileNotFoundError(f"Video bulunamadı: {video_path}")

    videotype = video_path.suffix

    print("=== SuperAnimal Ayarları ===")
    print(f"Video yolu         : {video_path}")
    print(f"Video tipi         : {videotype}")
    print(f"SuperAnimal modeli : {superanimal_name}")
    print(f"Pose modeli        : {model_name}")
    print(f"Detector           : {detector_name}")
    print(f"pcutoff            : {pcutoff}")
    print("=============================")

    # ==============================
    # 3. SUPERANIMAL INFERENCE
    # ==============================
    print("SuperAnimal video analizi başlıyor...")

    start_time = time.time()
    deeplabcut.video_inference_superanimal(
        [str(video_path)],
        superanimal_name,
        model_name=model_name,
        detector_name=detector_name,
        videotype=videotype,
        video_adapt=True,
        scale_list=scale_list,
        pcutoff=pcutoff,
    )

    end_time = time.time()
    elapsed = end_time - start_time
    print(f"\nCPU üzerinde SuperAnimal inference süresi: {elapsed:.2f} saniye\n")

    print("SuperAnimal video analizi tamamlandı.\n")

    # ==============================
    # 4. LABELED VIDEO'YU BUL
    # ==============================
    directory = video_path.parent
    basename = video_path.stem
    pattern = f"{basename}*{superanimal_name}*_labeled_after_adapt.mp4"

    print(f"Labeled video için aranacak pattern: {pattern}")
    matches = list(directory.glob(pattern))

    if not matches:
        print("UYARI: Labeled video bulunamadı.")
        return

    labeled_video_path = matches[0]
    print("Bulunan labeled video dosyası:")
    print(labeled_video_path)

    # ==============================
    # 5. VIDEOYU AÇ
    # ==============================
    try:
        os.startfile(labeled_video_path)  # Windows
        print("Labeled video varsayılan oynatıcı ile açıldı.")
    except Exception as e:
        print("Video otomatik açılamadı, lütfen aşağıdaki yolu manuel açın:")
        print(labeled_video_path)
        print("Hata:", e)

if __name__ == "__main__":
    run_superanimal_inference()
