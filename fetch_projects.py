import requests
import os
import json
import csv
from datetime import datetime, timedelta

GITHUB_API = "https://api.github.com/search/repositories"
HEADERS = {"Authorization": f"token {os.getenv('GITHUB_TOKEN')}"}
TOPICS = ["ai", "ai-agent", "llm"]  # Fetch separately for each topic
PER_PAGE = 50
PAGES = 10
MIN_STARS = 10000
MAX_REPOS = 100
OUTPUT_FILE = "README.md"  # Output file name changed to README.md
EXCLUDE_FILE = "excluded-repos.txt"  # File containing repos to exclude
CSV_FILE = "repos.csv"  # CSV file to store repository data
LOGO_CSV_FILE = "logos.csv"

# OpenAI API configuration
OPENAI_API_URL = "https://api.openai.com/v1/chat/completions"
OPENAI_HEADERS = {
    "Authorization": f"Bearer {os.getenv('OPENAI_API_KEY')}",
    "Content-Type": "application/json"
}


def fetch_repositories(topic):
    repos = []
    one_year_ago = datetime.now() - timedelta(days=365)  # Calculate the date one year ago
    for page in range(1, PAGES + 1):
        params = {
            "q": f"topic:{topic} stars:>={MIN_STARS} pushed:>={one_year_ago.strftime('%Y-%m-%d')}",
            "sort": "stars",  # Sort by stars
            "order": "desc",   # Descending order
            "per_page": PER_PAGE,
            "page": page
        }
        response = requests.get(GITHUB_API, headers=HEADERS, params=params)
        repos_curr = response.json().get("items", [])
        if len(repos_curr) == 0:
            break
        repos.extend(repos_curr)
        print(f"Repos added {len(repos_curr)} of {len(repos)} at topic [{topic}] page [{page}]")
    
    return repos


def format_stars(stars):
    """Format the number of stars to be in k or m units."""
    if stars >= 1_000_000:
        return f"{stars / 1_000_000:.1f}m"  # Format to 'm' for millions
    elif stars >= 1_000:
        return f"{stars / 1_000:.1f}k"  # Format to 'k' for thousands
    else:
        return str(stars)  # No formatting for less than 1000

def load_excluded():
    """
    Load excluded repositories from excluded-repos.txt.

    Supports two formats per line:
    - owner/repo       → matches that exact full_name
    - name-or-prefix   → matches repository name only
    """
    excluded_full_names = set()
    excluded_names = set()

    if not os.path.exists(EXCLUDE_FILE):
        return excluded_full_names, excluded_names

    with open(EXCLUDE_FILE, "r") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue

            line_lower = line.lower()
            if "/" in line_lower:
                excluded_full_names.add(line_lower)
            else:
                excluded_names.add(line_lower)

    return excluded_full_names, excluded_names

def load_extra_repos():
    """Load additional repositories from extra-repos.txt."""
    extra_repos = []
    with open("extra-repos.txt", "r") as file:
        for line in file:
            owner_repo = line.strip()
            if owner_repo:
                owner, repo = owner_repo.split("/")
                extra_repos.append({"owner": owner, "name": repo})
    return extra_repos

def read_existing_repos_from_csv():
    """Read existing repositories from CSV file."""
    existing_repos = {}
    existing_repo_ids = set()
    
    if not os.path.exists(CSV_FILE):
        return existing_repos, existing_repo_ids
    
    try:
        with open(CSV_FILE, 'r', newline='', encoding='utf-8') as file:
            reader = csv.DictReader(file)
            for row in reader:
                repo_id = int(row['id'])
                existing_repo_ids.add(repo_id)
                existing_repos[repo_id] = {
                    'id': repo_id,
                    'owner': row['owner'],
                    'name': row['name'],
                    'stars': int(row['stars']),
                    'url': row['url'],
                    'business_model': row.get('business_model', '')
                }
        print(f"Loaded {len(existing_repos)} repositories from CSV")
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        return {}, set()
    
    return existing_repos, existing_repo_ids

def fetch_extra_repo_details(extra_repos):
    """Fetch details for repositories listed in extra-repos.txt."""
    detailed_repos = []
    for repo in extra_repos:
        url = f"https://api.github.com/repos/{repo['owner']}/{repo['name']}"
        response = requests.get(url, headers=HEADERS)
        if response.status_code == 200:
            detailed_repos.append(response.json())
        else:
            print(f"Failed to fetch details for {repo['owner']}/{repo['name']}")
    return detailed_repos

def refresh_existing_repos(existing_repos):
    """Refresh cached metadata and remove repositories that are archived."""
    for repo_id, repo_data in list(existing_repos.items()):
        url = f"https://api.github.com/repos/{repo_data['owner']}/{repo_data['name']}"
        response = requests.get(url, headers=HEADERS)
        if response.status_code != 200:
            print(f"Failed to refresh details for {repo_data['owner']}/{repo_data['name']}")
            continue

        repository = response.json()
        if repository.get("archived"):
            del existing_repos[repo_id]
            continue

        owner = repository["owner"]["login"]
        existing_repos[repo_id].update({
            "owner": owner,
            "name": repository["name"],
            "stars": repository["stargazers_count"],
            "url": repository["html_url"]
        })

def generate_business_model(repository):
    prompt = f"""
You are an AI business consultant. Describe following repository in one sentence (around 20 words) to describe what capacities it has that can help me make money. 

- Repository: {repository['name']}
- Description: {repository['description'] or 'No description'}
- URL: {repository['html_url']}
- Stars: {repository['stargazers_count']}

Note:
- Highlight keywords in bold.
- Return only the 25-word business analysis as plain text (no JSON, no formatting, no extra explanation). 
- Do not include any other text than the business analysis.
- Do not include the repository name and URL in the business analysis.
"""

    payload = {
        "model": "gpt-5-mini",
        "messages": [
            {
                "role": "system",
                "content": "You are a business analyst expert in AI monetization. Provide concise, actionable business insights."
            },
            {
                "role": "user", 
                "content": prompt
            }
        ],
    }
    
    response = requests.post(OPENAI_API_URL, headers=OPENAI_HEADERS, json=payload)
    
    if response.status_code != 200:
        raise Exception(f"OpenAI API error: {response.status_code} - {response.text}")
    
    result = response.json()
    business_model = result['choices'][0]['message']['content'].strip()
    
    print(f"Generated business model for {repository['name']}")
    return business_model


def convert_csv_to_readme():
    """Read repository data and render the sorted README table with available logos.

    Applies the same exclusion rules as the fetch step so anything listed in
    excluded-repos.txt is filtered out from the final markdown as well.
    """
    # Read existing repos from CSV (including any new ones we just added)
    existing_repos, _ = read_existing_repos_from_csv()
    
    if not existing_repos:
        print("No repositories found in CSV")
        return
    
    # Load exclusion rules (owner/repo and name-only)
    excluded_full_names, excluded_names = load_excluded()

    # Convert to list and filter out excluded + sort by stars
    repos_list = []
    for repo_data in existing_repos.values():
        owner = repo_data["owner"]
        name = repo_data["name"]
        full_name = f"{owner}/{name}"

        full_name_lower = full_name.lower()
        name_lower = name.lower()

        if full_name_lower in excluded_full_names or name_lower in excluded_names:
            continue

        repos_list.append(repo_data)

    repos_list.sort(key=lambda x: x['stars'], reverse=True)
    repos_list = repos_list[:MAX_REPOS]

    logos = {}
    with open(LOGO_CSV_FILE, 'r', newline='', encoding='utf-8') as file:
        for row in csv.DictReader(file):
            key = (row['owner'].lower(), row['name'].lower())
            logos.setdefault(key, row['logo'])

    def escape_cell(value):
        return str(value).replace('\n', ' ').replace('|', '\\|')

    with open(OUTPUT_FILE, "w") as file:
        file.write("# Make Money With AI\n\n")
        file.write("**Make Money With AI** is a curated list of AI tools and projects that help you turn open-source into income.\n\n")

        file.write("""<div align="center">

[![GitHub stars](https://img.shields.io/github/stars/garylab/MakeMoneyWithAI?style=social)](https://github.com/garylab/MakeMoneyWithAI/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/garylab/MakeMoneyWithAI?style=social)](https://github.com/garylab/MakeMoneyWithAI/network/members)
[![GitHub issues](https://img.shields.io/github/issues/garylab/MakeMoneyWithAI)](https://github.com/garylab/MakeMoneyWithAI/issues)
[![GitHub last commit](https://img.shields.io/github/last-commit/garylab/MakeMoneyWithAI)](https://github.com/garylab/MakeMoneyWithAI/commits)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

""")

        file.write("| NO | Name | Stars | How to make money with this repository |\n")
        file.write("| --- | --- | --- | --- |\n")
        for index, repo_data in enumerate(repos_list, start=1):
            stars = format_stars(repo_data['stars'])
            business_model = repo_data.get('business_model', '')
            logo = logos.get((repo_data['owner'].lower(), repo_data['name'].lower()))
            image = f'<img src="{logo}" width="14" height="14" /> ' if logo else ''
            name = f"{image}**[{repo_data['name']}]({repo_data['url']})**"
            file.write(
                f"| {index} | {escape_cell(name)} | "
                f"{escape_cell(f'⭐{stars}')} | {escape_cell(business_model)} |\n"
            )

        file.write(
            "\n## Star History\n\n"
            "[![GitHub stars over time for Make Money With AI]"
            "(https://api.star-history.com/chart?repos=garylab/MakeMoneyWithAI&type=date)]"
            "(https://www.star-history.com/?repos=garylab/MakeMoneyWithAI&type=date)\n"
        )
    
    print(f"Converted {len(repos_list)} repositories from CSV to README.md")

def save_repos_to_csv(repos_dict):
    """Save all repositories to CSV file, applying exclusion rules."""
    if not repos_dict:
        print("No repositories to save to CSV")
        return
    
    # Load exclusion rules (owner/repo and name-only)
    excluded_full_names, excluded_names = load_excluded()

    # Convert to list, apply exclusions, and sort by stars for CSV consistency
    repos_list = []
    for repo_data in repos_dict.values():
        owner = repo_data["owner"]
        name = repo_data["name"]
        full_name = f"{owner}/{name}"

        full_name_lower = full_name.lower()
        name_lower = name.lower()

        if full_name_lower in excluded_full_names or name_lower in excluded_names:
            continue

        repos_list.append(repo_data)
    repos_list.sort(key=lambda x: x['stars'], reverse=True)
    repos_list = repos_list[:MAX_REPOS]
    
    # Save to CSV file
    with open(CSV_FILE, 'w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['id', 'owner', 'name', 'stars', 'url', 'business_model'])
        
        for repo_data in repos_list:
            writer.writerow([
                repo_data['id'],
                repo_data['owner'],
                repo_data['name'],
                repo_data['stars'],
                repo_data['url'],
                repo_data.get('business_model', '')
            ])
    
    print(f"Saved {len(repos_list)} repositories to CSV file")


def main(max_repos=None):
    if not os.getenv('GITHUB_TOKEN'):
        raise ValueError("GITHUB_TOKEN is not set")
    
    if not os.getenv('OPENAI_API_KEY'):
        raise ValueError("OPENAI_API_KEY is not set")

    # 1. Read existing repos from CSV file
    print("Reading existing repositories from CSV...")
    existing_repos, existing_repo_ids = read_existing_repos_from_csv()
    refresh_existing_repos(existing_repos)
    
    # 2. Fetch all repos from GitHub API
    excluded_full_names, excluded_names = load_excluded()

    # Add extra repositories first so they are always included even when max_repos is set
    extra_repos = load_extra_repos()
    extra_repo_details = fetch_extra_repo_details(extra_repos)
    print(f"Loaded {len(extra_repo_details)} extra repositories")

    all_repos = list(extra_repo_details)
    for topic in TOPICS:
        all_repos.extend(fetch_repositories(topic))
    
    # 3. Process all repos and generate business models for new ones
    seen = set()
    unique_repos = []
    
    # Respect optional max_repos limit
    repos_to_process = all_repos if max_repos is None else all_repos[:max_repos]

    for repo in repos_to_process:
        # Skip archived repositories
        if repo.get("archived"):
            continue

        # Build identifiers for exclusion checks
        owner_login = repo["owner"]["login"]
        name = repo["name"]
        full_name = repo.get("full_name", f"{owner_login}/{name}")

        full_name_lower = full_name.lower()
        name_lower = name.lower()

        # Exclude if matches either full_name or name-only rule
        if full_name_lower in excluded_full_names or name_lower in excluded_names:
            continue

        if repo["id"] in seen:
            continue

        seen.add(repo["id"])
        unique_repos.append(repo)

        # Check if this repo is new (not in existing CSV) and generate business model
        if repo["id"] not in existing_repo_ids:
            try:
                business_model = generate_business_model(repo)
            except Exception as e:
                # If the OpenAI call fails for any reason, fall back gracefully
                print(f"Failed to generate business model for {full_name}: {e}")
                business_model = repo.get("description") or ""

            # Add to existing repos with business model
            existing_repos[repo["id"]] = {
                'id': repo["id"],
                'owner': owner_login,
                'name': name,
                'stars': repo['stargazers_count'],
                'url': repo['html_url'],
                'business_model': business_model
            }
    
    print(f"Total unique repos: {len(unique_repos)}")
    
    # 4. Save all repositories (existing + new) to CSV
    save_repos_to_csv(existing_repos)
    
    # 5. Read from CSV and convert to README.md
    convert_csv_to_readme()


if __name__ == "__main__":
    import sys
    max_repos = int(sys.argv[1]) if len(sys.argv) > 1 else None
    main(max_repos)