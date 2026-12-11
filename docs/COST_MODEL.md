# Учёт расходов

Плановая формула: rental_seconds / 3600 × hourly_rate + storage_GB_hours × rate
+ egress_GB × rate. Валюта и тариф обязательны; неизвестная стоимость — null, не ноль.
GPU active time и оплачиваемое время аренды — разные величины. Простой и хранение
после выключения сервера могут тарифицироваться; правила провайдера ещё не выбраны.

Для каждой задачи: этапы, load/inference/export wall time, GPU active/reserved time,
RAM/VRAM peaks, input/output bytes, traffic, retries, model revision/config, cost estimate.
Для локального CPU benchmark измеряются synthesis time, RTF и sampled process RSS.
GPU time=0 соответствует CPU-only запуску. Rental и стоимость остаются null.

Бюджеты day/month и лимиты должны храниться в БД и меняться администратором.
До выдачи задачи резервировать расход; при нехватке — queued с причиной budget_wait.
Параллельные workers не должны превышать бюджет из-за неатомарной проверки.
