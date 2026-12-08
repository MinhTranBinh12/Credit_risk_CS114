from src.metrics import load_all_results


def main():
    df = load_all_results()
    if df.empty:
        print("Chưa có file kết quả nào trong thư mục results/.")
        return

    print("\nBảng so sánh kết quả các mô hình:")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
