"""Download the videos of a YouTube channel or playlist to data/raw/videos.csv.

Usage (from the project root):
    python -m src.fetch_data @channelhandle
    python -m src.fetch_data "https://www.youtube.com/playlist?list=PL..."
"""
import argparse
import os
import re
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "videos.csv"


def resolve_playlist_id(youtube, source):
    """Turn a channel handle/ID/URL or a playlist ID/URL into a playlist ID."""
    source = source.strip()
    match = re.search(r"[?&]list=([\w-]+)", source)
    if match:
        return match.group(1)

    channel_id = re.search(r"(?:^|/channel/)(UC[\w-]{22})(?:$|[/?])", source)
    handle = re.search(r"(?:^|/)@([^/?\s]+)", source)
    if channel_id:
        query = {"id": channel_id.group(1)}
    elif handle:
        query = {"forHandle": handle.group(1)}
    elif re.fullmatch(r"(PL|UU|FL|OL)[\w-]+", source):
        return source
    else:
        raise ValueError(f"Not a recognised channel or playlist: {source}")

    items = youtube.channels().list(part="contentDetails", **query).execute().get("items", [])
    if not items:
        raise ValueError(f"Channel not found: {source}")
    return items[0]["contentDetails"]["relatedPlaylists"]["uploads"]


def get_video_ids(youtube, playlist_id):
    ids, page_token = [], None
    while True:
        page = youtube.playlistItems().list(
            part="contentDetails", playlistId=playlist_id, maxResults=50, pageToken=page_token
        ).execute()
        ids += [item["contentDetails"]["videoId"] for item in page["items"]]
        page_token = page.get("nextPageToken")
        if not page_token:
            return list(dict.fromkeys(ids))  # drop duplicates, keep order


def get_videos(youtube, video_ids):
    rows = []
    for i in range(0, len(video_ids), 50):
        page = youtube.videos().list(
            part="snippet,statistics,contentDetails", id=",".join(video_ids[i:i + 50])
        ).execute()
        for item in page["items"]:
            snippet, stats = item["snippet"], item.get("statistics", {})
            rows.append({
                "video_id": item["id"],
                "title": snippet["title"],
                "description": snippet.get("description", ""),
                "published_at": snippet["publishedAt"],
                "tags": "|".join(snippet.get("tags", [])),
                "category_id": snippet.get("categoryId"),
                "duration": item.get("contentDetails", {}).get("duration"),
                # Missing when the owner hides them, so leave them empty, not 0.
                "views": stats.get("viewCount"),
                "likes": stats.get("likeCount"),
                "comments": stats.get("commentCount"),
            })
    df = pd.DataFrame(rows)
    df["fetched_at"] = pd.Timestamp.now(tz="UTC").isoformat()
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", help="channel handle/ID/URL or playlist ID/URL")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    key = os.getenv("YOUTUBE_API_KEY")
    if not key:
        sys.exit("YOUTUBE_API_KEY is empty. Copy .env.example to .env and add your key.")

    youtube = build("youtube", "v3", developerKey=key)
    try:
        video_ids = get_video_ids(youtube, resolve_playlist_id(youtube, args.source))
        if not video_ids:
            sys.exit("No videos found.")
        df = get_videos(youtube, video_ids)
    except ValueError as error:
        sys.exit(str(error))
    except HttpError as error:
        # str(error) contains the request URL with the API key, so print only the reason.
        sys.exit(f"YouTube API error {error.resp.status}: {error.reason}")

    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_PATH, index=False, encoding="utf-8")
    print(f"Saved {len(df)} of {len(video_ids)} videos to {RAW_PATH}")


if __name__ == "__main__":
    main()
