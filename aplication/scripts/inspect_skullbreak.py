import torch
from pathlib import Path

def analyze_skullbreak():
    """Analýza pre komplexný SkullBreak dataset"""
    
    base_path = Path.home() / "implant_generation/processed/downsampled/skullbreak"
    
    print("=== ANALÝZA SKULLBREAK DATASETU ===")
    
    # Kompletné lebky - jednoduchá štruktúra
    complete_path = base_path / "complete_skull"
    complete_files = list(complete_path.glob("*.pt"))
    print(f"📁 Kompletné lebky: {len(complete_files)} súborov")
    
    if complete_files:
        data = torch.load(complete_files[0], weights_only=False)
        print(f"   Prvý súbor: {data.pos.shape[0]} vrcholov")
    
    # Defektné lebky - komplexná štruktúra s podpriečinkami
    defective_path = base_path / "defective_skull"
    defective_types = [d for d in defective_path.iterdir() if d.is_dir()]
    
    print(f"\n📁 Defektné lebky (podtypy):")
    total_defective = 0
    for defect_type in defective_types:
        files = list(defect_type.glob("*.pt"))
        total_defective += len(files)
        print(f"   ├─ {defect_type.name}: {len(files)} súborov")
        if files:
            data = torch.load(files[0], weights_only=False)
            print(f"   │   Prvý súbor: {data.pos.shape[0]} vrcholov")
    
    print(f"   └─ CELKOM defektných: {total_defective}")
    
    # Implantáty - komplexná štruktúra s podpriečinkami
    implant_path = base_path / "implant"
    implant_types = [d for d in implant_path.iterdir() if d.is_dir()]
    
    print(f"\n📁 Implantáty (podtypy):")
    total_implant = 0
    for implant_type in implant_types:
        files = list(implant_type.glob("*.pt"))
        total_implant += len(files)
        print(f"   ├─ {implant_type.name}: {len(files)} súborov")
        if files:
            data = torch.load(files[0], weights_only=False)
            print(f"   │   Prvý súbor: {data.pos.shape[0]} vrcholov")
    
    print(f"   └─ CELKOM implantátov: {total_implant}")

def check_skullbreak_structure():
    """Kontrola štruktúry SkullBreak"""
    
    base_path = Path.home() / "implant_generation/processed/downsampled/skullbreak"
    
    print("\n=== ŠTRUKTÚRA SKULLBREAK ===")
    
    # Zoznam všetkých podpriečinkov
    for item in base_path.rglob("*"):
        if item.is_dir():
            level = len(item.relative_to(base_path).parts)
            indent = "  " * level
            files_count = len(list(item.glob("*.pt")))
            if files_count > 0:
                print(f"{indent}📁 {item.name}/ ({files_count} súborov)")
            else:
                print(f"{indent}📁 {item.name}/")

if __name__ == "__main__":
    analyze_skullbreak()
    check_skullbreak_structure()
    print("\n🎉 ANALÝZA HOTOVÁ!")