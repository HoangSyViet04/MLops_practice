-- Khi container Postgres khởi động lần đầu tiên, nó tự chạy file .sql này
-- Mục đích: Tạo thêm 1 database tên 'mlflow' (database 'airflow' đã được tạo tự động ở dưới)
CREATE DATABASE mlflow;