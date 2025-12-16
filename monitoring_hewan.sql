-- phpMyAdmin SQL Dump
-- version 5.2.1
-- https://www.phpmyadmin.net/
--
-- Host: localhost
-- Waktu pembuatan: 13 Des 2025 pada 16.32
-- Versi server: 10.4.32-MariaDB
-- Versi PHP: 8.2.12

SET SQL_MODE = "NO_AUTO_VALUE_ON_ZERO";
START TRANSACTION;
SET time_zone = "+00:00";


/*!40101 SET @OLD_CHARACTER_SET_CLIENT=@@CHARACTER_SET_CLIENT */;
/*!40101 SET @OLD_CHARACTER_SET_RESULTS=@@CHARACTER_SET_RESULTS */;
/*!40101 SET @OLD_COLLATION_CONNECTION=@@COLLATION_CONNECTION */;
/*!40101 SET NAMES utf8mb4 */;

--
-- Database: `monitoring_hewan`
--

-- --------------------------------------------------------

--
-- Struktur dari tabel `analisis_kesehatan`
--

CREATE TABLE `analisis_kesehatan` (
  `id` int(11) NOT NULL,
  `jenis_hewan` varchar(50) DEFAULT NULL,
  `tanggal_analisis` date DEFAULT NULL,
  `total_data` int(11) DEFAULT NULL,
  `persentase_sehat` float DEFAULT NULL,
  `persentase_kurang_sehat` float DEFAULT NULL,
  `persentase_sakit` float DEFAULT NULL,
  `status_akhir` varchar(50) DEFAULT NULL,
  `confidence_score` float DEFAULT NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci;

-- --------------------------------------------------------

--
-- Struktur dari tabel `deteksi_hewan`
--

CREATE TABLE `deteksi_hewan` (
  `id` int(11) NOT NULL,
  `jenis_hewan` varchar(50) DEFAULT NULL,
  `tingkat_kepercayaan` float DEFAULT NULL,
  `bounding_box` longtext CHARACTER SET utf8mb4 COLLATE utf8mb4_bin DEFAULT NULL CHECK (json_valid(`bounding_box`)),
  `pose_keypoints` longtext CHARACTER SET utf8mb4 COLLATE utf8mb4_bin DEFAULT NULL CHECK (json_valid(`pose_keypoints`)),
  `kondisi_kesehatan` varchar(50) DEFAULT NULL,
  `tingkat_aktivitas` float DEFAULT NULL,
  `timestamp_deteksi` timestamp NOT NULL DEFAULT current_timestamp(),
  `status_pose` varchar(20) DEFAULT NULL,
  `confidence_pose` float DEFAULT NULL,
  `movement_pattern` varchar(50) DEFAULT NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci;

-- --------------------------------------------------------

--
-- Struktur dari tabel `deteksi_makan`
--

CREATE TABLE `deteksi_makan` (
  `id` int(11) NOT NULL,
  `jenis_hewan` varchar(50) DEFAULT NULL,
  `waktu_makan` timestamp NOT NULL DEFAULT current_timestamp() ON UPDATE current_timestamp(),
  `durasi_makan` int(11) DEFAULT NULL,
  `confidence` float DEFAULT NULL,
  `bounding_box` longtext CHARACTER SET utf8mb4 COLLATE utf8mb4_bin DEFAULT NULL CHECK (json_valid(`bounding_box`)),
  `pose_selama_makan` longtext CHARACTER SET utf8mb4 COLLATE utf8mb4_bin DEFAULT NULL CHECK (json_valid(`pose_selama_makan`))
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci;

-- --------------------------------------------------------

--
-- Struktur dari tabel `jumlah_makan_harian`
--

CREATE TABLE `jumlah_makan_harian` (
  `id` int(11) NOT NULL,
  `jenis_hewan` varchar(50) DEFAULT NULL,
  `tanggal` date DEFAULT NULL,
  `jumlah_makan` int(11) DEFAULT NULL,
  `total_durasi` int(11) DEFAULT NULL,
  `rata_rata_durasi` float DEFAULT NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci;

-- --------------------------------------------------------

--
-- Struktur dari tabel `kesehatan_final`
--

CREATE TABLE `kesehatan_final` (
  `id` int(11) NOT NULL,
  `jenis_hewan` varchar(50) DEFAULT NULL,
  `tanggal` date DEFAULT NULL,
  `status_aktivitas` varchar(50) DEFAULT NULL,
  `status_pola_makan` varchar(50) DEFAULT NULL,
  `status_kesehatan_final` varchar(50) DEFAULT NULL,
  `rekomendasi` text DEFAULT NULL,
  `confidence_score` float DEFAULT NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci;

-- --------------------------------------------------------

--
-- Struktur dari tabel `rekomendasi_kesehatan`
--

CREATE TABLE `rekomendasi_kesehatan` (
  `id` int(11) NOT NULL,
  `jenis_hewan` varchar(50) DEFAULT NULL,
  `status_kesehatan` varchar(50) DEFAULT NULL,
  `status_aktivitas` varchar(50) DEFAULT NULL,
  `status_pola_makan` varchar(50) DEFAULT NULL,
  `rekomendasi` text DEFAULT NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci;

--
-- Dumping data untuk tabel `rekomendasi_kesehatan`
--

INSERT INTO `rekomendasi_kesehatan` (`id`, `jenis_hewan`, `status_kesehatan`, `status_aktivitas`, `status_pola_makan`, `rekomendasi`) VALUES
(1, 'bird', 'Sehat', 'Aktif dan Sehat', 'Pola Makan Normal', 'Kondisi sangat baik, lanjutkan pola perawatan.'),
(2, 'bird', 'Kurang Sehat', 'Kurang Aktif', 'Pola Makan Kurang', 'Berikan makanan bergizi dan periksa lingkungan kandang.'),
(3, 'cat', 'Sehat', 'Aktif Normal', 'Pola Makan Normal', 'Kucing dalam kondisi baik, pertahankan pola makan.'),
(4, 'cat', 'Sakit', 'Tidak Aktif', 'Tidak Makan', 'Segera bawa ke dokter hewan untuk pemeriksaan.'),
(5, 'dog', 'Sehat', 'Aktif dan Sehat', 'Pola Makan Normal', 'Anjing sehat dan aktif, pertahankan rutinitas.'),
(6, 'dog', 'Perlu Perhatian', 'Kurang Aktif', 'Pola Makan Kurang', 'Tingkatkan interaksi dan periksa nafsu makan.'),
(7, 'rabbit', 'Sehat', 'Aktif Normal', 'Pola Makan Normal', 'Kelinci sehat, berikan sayuran segar setiap hari.');

--
-- Indexes for dumped tables
--

--
-- Indeks untuk tabel `analisis_kesehatan`
--
ALTER TABLE `analisis_kesehatan`
  ADD PRIMARY KEY (`id`);

--
-- Indeks untuk tabel `deteksi_hewan`
--
ALTER TABLE `deteksi_hewan`
  ADD PRIMARY KEY (`id`);

--
-- Indeks untuk tabel `deteksi_makan`
--
ALTER TABLE `deteksi_makan`
  ADD PRIMARY KEY (`id`);

--
-- Indeks untuk tabel `jumlah_makan_harian`
--
ALTER TABLE `jumlah_makan_harian`
  ADD PRIMARY KEY (`id`);

--
-- Indeks untuk tabel `kesehatan_final`
--
ALTER TABLE `kesehatan_final`
  ADD PRIMARY KEY (`id`);

--
-- Indeks untuk tabel `rekomendasi_kesehatan`
--
ALTER TABLE `rekomendasi_kesehatan`
  ADD PRIMARY KEY (`id`);

--
-- AUTO_INCREMENT untuk tabel yang dibuang
--

--
-- AUTO_INCREMENT untuk tabel `analisis_kesehatan`
--
ALTER TABLE `analisis_kesehatan`
  MODIFY `id` int(11) NOT NULL AUTO_INCREMENT;

--
-- AUTO_INCREMENT untuk tabel `deteksi_hewan`
--
ALTER TABLE `deteksi_hewan`
  MODIFY `id` int(11) NOT NULL AUTO_INCREMENT;

--
-- AUTO_INCREMENT untuk tabel `deteksi_makan`
--
ALTER TABLE `deteksi_makan`
  MODIFY `id` int(11) NOT NULL AUTO_INCREMENT;

--
-- AUTO_INCREMENT untuk tabel `jumlah_makan_harian`
--
ALTER TABLE `jumlah_makan_harian`
  MODIFY `id` int(11) NOT NULL AUTO_INCREMENT;

--
-- AUTO_INCREMENT untuk tabel `kesehatan_final`
--
ALTER TABLE `kesehatan_final`
  MODIFY `id` int(11) NOT NULL AUTO_INCREMENT;

--
-- AUTO_INCREMENT untuk tabel `rekomendasi_kesehatan`
--
ALTER TABLE `rekomendasi_kesehatan`
  MODIFY `id` int(11) NOT NULL AUTO_INCREMENT, AUTO_INCREMENT=8;
COMMIT;

/*!40101 SET CHARACTER_SET_CLIENT=@OLD_CHARACTER_SET_CLIENT */;
/*!40101 SET CHARACTER_SET_RESULTS=@OLD_CHARACTER_SET_RESULTS */;
/*!40101 SET COLLATION_CONNECTION=@OLD_COLLATION_CONNECTION */;
