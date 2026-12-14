Процесс оценки качества непараметрических оценщиков взаимной информации (CCA, KSG, WKL):

1) Установка репозитория

git clone https://github.com/shkaf2m/nonparametric_mi.git

cd nonparametric_mi

git submodule update --init --recursive

2) Установка зависимостей

python3 -m venv venv
source ~/venv/bin/activate
pip install -r requirements.txt

3) Генерация бенчмарков:

python3 generate_benchmark_validate.py --out benchmarks/validation

python3 generate_benchmark_independ.py --out benchmarks/independ

4) Запуск оценщиков (не обязательно, результаты сохранены в results):

python3 run_estimators_independ.py --benchmarks benchmarks/independ --out results/independ

python3 run_estimators_validation.py --benchmarks benchmarks/validation --out results/validation

5) Визуализация графиков:

python3 validate_visualize_split.py --results results/validation/ --type curse

python3 validate_visualize_split.py --results results/validation/ --type custom

python3 validate_visualize_dimension.py --results results/validation/ --benchmarks benchmarks/validation/ --sample-size 1000 --type curse

python3 validate_visualize_dimension.py --results results/validation/ --benchmarks benchmarks/validation/ --sample-size 1000 --type custom

python3 independ_visualize_split.py --results results/independ/

python3 independ_visualize_dimension.py --results results/independ/ --sample-size 1000
