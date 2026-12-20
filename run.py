"""Пересчитать финальные результаты без настройки по тесту."""
from pipeline import fit, threadpool_limits
from analysis_fire import evaluate
from explain import explain

if __name__ == '__main__':
    fit()
    evaluate()
    with threadpool_limits(limits=2):
        explain()
    from figures import plot_all
    plot_all()
