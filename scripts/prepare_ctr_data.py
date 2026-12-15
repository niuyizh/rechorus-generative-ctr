#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""Prepare ReChorus CTR datasets for MovieLens-1M and MIND-Large."""

import argparse
import json
import os
import subprocess
import zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def get_time_range(hour):
	if 5 <= hour <= 8:
		return 0
	if 8 < hour < 11:
		return 1
	if 11 <= hour <= 12:
		return 2
	if 12 < hour <= 15:
		return 3
	if 15 < hour <= 17:
		return 4
	if 18 <= hour <= 19:
		return 5
	if 19 < hour <= 21:
		return 6
	if hour > 21:
		return 7
	return 8


def ensure_zip_extracted(zip_path, target_dir):
	target_dir.mkdir(parents=True, exist_ok=True)
	marker = target_dir / ".extracted"
	if marker.exists():
		return
	print(f"Extracting {zip_path} -> {target_dir}")
	with zipfile.ZipFile(zip_path, "r") as zf:
		zf.extractall(target_dir)
	marker.write_text("ok\n")


def five_core_filter(interactions, user_idx, item_idx, min_count=5):
	while True:
		user_freq, item_freq = defaultdict(int), defaultdict(int)
		for row in interactions:
			user_freq[row[user_idx]] += 1
			item_freq[row[item_idx]] += 1
		select_u = {u for u, c in user_freq.items() if c >= min_count}
		select_i = {i for i, c in item_freq.items() if c >= min_count}
		print(f"5-core users {len(select_u)}/{len(user_freq)}, items {len(select_i)}/{len(item_freq)}")
		filtered = [row for row in interactions if row[user_idx] in select_u and row[item_idx] in select_i]
		if len(filtered) == len(interactions):
			return filtered
		interactions = filtered


def add_time_features(df):
	df["timestamp"] = pd.to_datetime(df["time"], unit="s")
	df["c_hour_c"] = df["timestamp"].dt.hour
	df["c_weekday_c"] = df["timestamp"].dt.weekday
	df["date"] = df["timestamp"].dt.date
	df["c_period_c"] = df["c_hour_c"].apply(get_time_range)
	min_date = df["date"].min()
	df["c_day_f"] = (df["date"] - min_date).apply(lambda x: x.days)
	return df


def assign_impression_ids(df):
	df = df.copy()
	df["last_user_id"] = df["user_id"].shift(1)
	impression_ids = []
	impression_len = 0
	current_impid = 0
	for uid, last_uid in tqdm(df[["user_id", "last_user_id"]].to_numpy(), desc="Assign impression ids"):
		if uid == last_uid:
			if impression_len >= 20:
				current_impid += 1
				impression_len = 1
			else:
				impression_len += 1
		else:
			current_impid += 1
			impression_len = 1
		impression_ids.append(current_impid)
	df["impression_id"] = impression_ids
	return df.drop(columns=["last_user_id"])


def save_json(obj, path):
	with open(path, "w") as f:
		json.dump(obj, f)


def prepare_movielens():
	work_dir = DATA_DIR / "MovieLens_1M"
	raw_dir = work_dir / "ml-1m"
	zip_path = raw_dir / "ml-1m.zip"
	if not zip_path.exists():
		raw_dir.mkdir(parents=True, exist_ok=True)
		url = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
		print(f"Downloading {url}")
		subprocess.check_call(["curl", "-L", "--fail", "-o", str(zip_path), url])
	ensure_zip_extracted(zip_path, raw_dir)
	data_dir = raw_dir / "ml-1m"
	if data_dir.exists():
		raw_data_dir = data_dir
	else:
		raw_data_dir = raw_dir

	interactions = []
	ratings_path = raw_data_dir / "ratings.dat"
	with open(ratings_path, encoding="latin-1") as f:
		for line in tqdm(f, desc="Read MovieLens ratings"):
			uid, iid, rating, ts = line.strip().split("::")
			label = 1 if float(rating) >= 4 else 0
			interactions.append([uid, float(ts), iid, label])
	interactions = five_core_filter(interactions, user_idx=0, item_idx=2)

	df = pd.DataFrame(interactions, columns=["original_user_id", "time", "news_id", "label"])
	df = add_time_features(df)
	user2newid = {u: i for i, u in enumerate(sorted(df.original_user_id.unique()), start=1)}
	item2newid = {i: j for j, i in enumerate(sorted(df.news_id.unique()), start=1)}
	df["user_id"] = df.original_user_id.map(user2newid)
	df["item_id"] = df.news_id.map(item2newid)
	df = df.sort_values(["user_id", "time"]).reset_index(drop=True)

	out_dir = DATA_DIR / "ML_1MCTR"
	out_dir.mkdir(parents=True, exist_ok=True)
	save_json({int(k): v for k, v in user2newid.items()}, out_dir / "user2newid.json")
	save_json({int(k): v for k, v in item2newid.items()}, out_dir / "item2newid.json")

	split1 = df.c_day_f.max() * 0.8
	split2 = df.c_day_f.max() * 0.9
	train = df[df.c_day_f <= split1].copy()
	val = df[(df.c_day_f > split1) & (df.c_day_f <= split2)].copy()
	test = df[df.c_day_f > split2].copy()
	train_u, train_i = set(train.user_id.unique()), set(train.item_id.unique())
	val = val[val.user_id.isin(train_u) & val.item_id.isin(train_i)].copy()
	test = test[test.user_id.isin(train_u) & test.item_id.isin(train_i)].copy()
	train, val, test = [assign_impression_ids(x) for x in [train, val, test]]
	cols = ["user_id", "item_id", "time", "label", "c_hour_c", "c_weekday_c", "c_period_c", "c_day_f", "impression_id"]
	train[cols].to_csv(out_dir / "train.csv", sep="\t", index=False)
	val[cols].to_csv(out_dir / "dev.csv", sep="\t", index=False)
	test[cols].to_csv(out_dir / "test.csv", sep="\t", index=False)

	item_meta = pd.read_csv(
		raw_data_dir / "movies.dat", sep="::", names=["movieId", "title", "genres"],
		encoding="latin-1", engine="python"
	)
	item_meta["movieId_str"] = item_meta.movieId.astype(str)
	item_select = item_meta[item_meta.movieId_str.isin(item2newid.keys())].copy()
	item_select["item_id"] = item_select.movieId_str.map(item2newid)
	genres2id = {g: i for i, g in enumerate(sorted(item_select.genres.unique()), start=1)}
	title2id = {t: i for i, t in enumerate(sorted(item_select.title.unique()), start=1)}
	item_select["i_genre_c"] = item_select.genres.map(genres2id)
	item_select["i_title_c"] = item_select.title.map(title2id)
	item_select[["item_id", "i_genre_c", "i_title_c"]].to_csv(out_dir / "item_meta.csv", sep="\t", index=False)
	print(f"Saved {out_dir}")


def mind_time_to_features(time_strs):
	timestamps = [datetime.strptime(t, "%m/%d/%Y %I:%M:%S %p") for t in tqdm(time_strs, desc="Parse MIND time")]
	ts = pd.Series(timestamps)
	min_date = ts.dt.date.min()
	return (
		ts.astype("int64") / 1e9,
		ts.dt.hour,
		ts.dt.weekday,
		ts.dt.hour.apply(get_time_range),
		(ts.dt.date - min_date).apply(lambda x: x.days),
	)


def prepare_mind():
	work_dir = DATA_DIR / "MIND_Large"
	raw_dir = work_dir / "MIND_large"
	train_zip = work_dir / "MINDlarge.zip"
	dev_zip = work_dir / "MINDlarge_dev.zip"
	if not train_zip.exists() or not dev_zip.exists():
		raise FileNotFoundError("Missing MINDlarge.zip or MINDlarge_dev.zip under data/MIND_Large")
	ensure_zip_extracted(train_zip, raw_dir / "train")
	ensure_zip_extracted(dev_zip, raw_dir / "dev")

	interactions = []
	user_freq, item_freq = defaultdict(int), defaultdict(int)
	for split in ["train", "dev"]:
		behaviors = raw_dir / split / "behaviors.tsv"
		with open(behaviors) as f:
			for line in tqdm(f, desc=f"Read MIND {split} behaviors"):
				sid, uid, time_str, _history, impressions = line.rstrip("\n").split("\t")
				for imp in impressions.split(" "):
					iid, label = imp.split("-")
					interactions.append([sid, uid, time_str, iid, int(label)])
					user_freq[uid] += 1
					item_freq[iid] += 1

	while True:
		select_u = {u for u, c in user_freq.items() if c >= 5}
		select_i = {i for i, c in item_freq.items() if c >= 5}
		print(f"5-core users {len(select_u)}/{len(user_freq)}, items {len(select_i)}/{len(item_freq)}")
		new_interactions = [row for row in interactions if row[1] in select_u and row[3] in select_i]
		if len(new_interactions) == len(interactions):
			break
		interactions = new_interactions
		user_freq, item_freq = defaultdict(int), defaultdict(int)
		for row in interactions:
			user_freq[row[1]] += 1
			item_freq[row[3]] += 1

	df = pd.DataFrame(interactions, columns=["session_id", "original_user_id", "time_str", "news_id", "label"])
	df["time"], df["c_hour_c"], df["c_weekday_c"], df["c_period_c"], df["c_day_f"] = mind_time_to_features(df.time_str)
	user2newid = {u: i for i, u in enumerate(sorted(df.original_user_id.unique()), start=1)}
	item2newid = {i: j for j, i in enumerate(sorted(df.news_id.unique()), start=1)}
	df["user_id"] = df.original_user_id.map(user2newid)
	df["item_id"] = df.news_id.map(item2newid)
	df = df.sort_values(["user_id", "time"]).reset_index(drop=True)

	out_dir = DATA_DIR / "MINDCTR"
	out_dir.mkdir(parents=True, exist_ok=True)
	save_json(user2newid, out_dir / "user2newid.json")
	save_json(item2newid, out_dir / "item2newid.json")

	train = df[df.c_day_f <= 5].copy()
	val_test = df[df.c_day_f > 5].copy().sort_values("time")
	session_by_time = val_test.session_id.drop_duplicates().tolist()
	mid = len(session_by_time) // 2
	val = val_test[val_test.session_id.isin(session_by_time[:mid])].copy()
	test = val_test[val_test.session_id.isin(session_by_time[mid:])].copy()
	train_u, train_i = set(train.user_id.unique()), set(train.item_id.unique())
	val = val[val.user_id.isin(train_u) & val.item_id.isin(train_i)].copy()
	test = test[test.user_id.isin(train_u) & test.item_id.isin(train_i)].copy()
	cols = ["user_id", "item_id", "time", "label", "c_hour_c", "c_weekday_c", "c_period_c", "c_day_f"]
	train[cols].to_csv(out_dir / "train.csv", sep="\t", index=False)
	val[cols].to_csv(out_dir / "dev.csv", sep="\t", index=False)
	test[cols].to_csv(out_dir / "test.csv", sep="\t", index=False)

	item_meta = pd.read_csv(raw_dir / "train" / "news.tsv", sep="\t", header=None)
	item_meta.columns = ["news_id", "category", "subcategory", "title", "abstract", "url", "title_entitiy", "abstract_entity"]
	item_select = item_meta[item_meta.news_id.isin(item2newid.keys())].copy()
	item_select["item_id"] = item_select.news_id.map(item2newid)
	category2id = {c: i for i, c in enumerate(sorted(item_select.category.unique()), start=1)}
	subcategory2id = {c: i for i, c in enumerate(sorted(item_select.subcategory.unique()), start=1)}
	item_select["i_category_c"] = item_select.category.map(category2id)
	item_select["i_subcategory_c"] = item_select.subcategory.map(subcategory2id)
	item_select[["item_id", "i_category_c", "i_subcategory_c"]].to_csv(out_dir / "item_meta.csv", sep="\t", index=False)
	print(f"Saved {out_dir}")


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("--dataset", choices=["ml", "mind", "all"], default="all")
	args = parser.parse_args()
	if args.dataset in ["ml", "all"]:
		prepare_movielens()
	if args.dataset in ["mind", "all"]:
		prepare_mind()


if __name__ == "__main__":
	main()
