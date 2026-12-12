# run_queue.ps1 - Part I/II/V training runs, in order
$py = "..\.venv\Scripts\python.exe"      # the GPU venv, so the CPU Python can't be used by mistake

& $py train.py yolo26s.pt VisDrone.yaml 100 00_yolo26s    # Part I baseline          ~6 h
& $py update_results.py                                   # refresh training_results.md
& $py train.py yolo26n.pt VisDrone.yaml 100 01_yolo26n    # Part II capacity         ~3 h
& $py update_results.py
& $py train.py yolo11s.pt VisDrone.yaml 100 02_yolo11s    # Part V other version     ~5 h
& $py update_results.py
& $py train.py yolo26m.pt VisDrone.yaml 100 03_yolo26m    # Part II capacity (bonus) ~12-15 h
& $py update_results.py
