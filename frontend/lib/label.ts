/**
 * label.ts — Mengubah nama teknis (kolom pipeline ML, nama model) menjadi
 * label yang mudah dibaca di website. Angka & data tetap dari API.
 */

const NAMA_FITUR: Record<string, string> = {
  Company: "Merek",
  TypeName: "Tipe",
  CPU_Kategori: "CPU",
  GPU_Merek: "GPU",
  OS: "OS",
  Inches: "Ukuran layar",
  Ram_log2: "RAM (×2)",
  Ram: "RAM",
  Weight: "Berat",
  CPU_GHz: "Clock CPU",
  PPI: "Kerapatan layar (PPI)",
  Lebar_px: "Lebar resolusi",
  Tinggi_px: "Tinggi resolusi",
  SSD_log2: "SSD (×2)",
  HDD_log2: "HDD (×2)",
  Flash_log2: "Flash (×2)",
  SSD_GB: "SSD",
  HDD_GB: "HDD",
  Flash_GB: "Flash",
  Touchscreen: "Layar sentuh",
  IPS: "Panel IPS",
};

const NAMA_SINGKAT: Record<string, string> = {
  Ram_log2: "RAM",
  SSD_log2: "SSD",
  HDD_log2: "HDD",
  Flash_log2: "Flash",
  CPU_GHz: "GHz",
  Weight: "Berat",
  PPI: "PPI",
  Inches: "Inci",
};

/**
 * "Company=Apple" -> "Merek: Apple", "Ram_log2" -> "RAM (×2)",
 * "Ram_log2^2" -> "RAM²", "Ram_log2*PPI" -> "RAM × PPI".
 */
export function labelFitur(nama: string): string {
  if (nama.includes("=")) {
    const [fitur, kategori] = nama.split("=", 2);
    return `${NAMA_FITUR[fitur] ?? fitur}: ${kategori}`;
  }
  if (nama.endsWith("^2")) {
    const f = nama.slice(0, -2);
    return `${NAMA_SINGKAT[f] ?? NAMA_FITUR[f] ?? f}²`;
  }
  if (nama.includes("*")) {
    return nama
      .split("*")
      .map((f) => NAMA_SINGKAT[f] ?? NAMA_FITUR[f] ?? f)
      .join(" × ");
  }
  return NAMA_FITUR[nama] ?? nama;
}

const NAMA_MODEL: Record<string, string> = {
  baseline_rata_rata: "Baseline (rata-rata)",
  ols_normal_equation: "Linear · Normal Equation",
  ols_gradient_descent: "Linear · Gradient Descent",
  ols_sklearn: "Linear · scikit-learn",
  ridge_manual: "Ridge · manual",
  ridge_sklearn: "Ridge · scikit-learn",
  polinomial_d2: "Polinomial derajat 2",
};

/** Nama model yang ringkas untuk tabel & grafik. */
export function labelModel(nama: string): string {
  return NAMA_MODEL[nama] ?? nama;
}
