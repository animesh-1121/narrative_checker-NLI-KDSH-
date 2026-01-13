import pandas as pd
import os

print("="*60)
print("FIXING CSV FORMAT")
print("="*60)

# Fix test.csv
print("\n1. Processing test.csv...")
test_df = pd.read_csv('data/test.csv')

print(f"   Original columns: {test_df.columns.tolist()}")
print(f"   Original shape: {test_df.shape}")

# Create the mapping
# story_id = book_name (this should match your novel filenames)
# backstory = content (this is the hypothetical backstory text)
test_fixed = pd.DataFrame({
    'story_id': test_df['book_name'],
    'backstory': test_df['content']
})

print(f"\n   New columns: {test_fixed.columns.tolist()}")
print(f"   Sample story_ids:")
for i, sid in enumerate(test_fixed['story_id'].head(5)):
    print(f"      {i+1}. {sid}")

# Check if these match novel files
novel_files = [f.replace('.txt', '') for f in os.listdir('data/novels') if f.endswith('.txt')]
print(f"\n   Sample novel files:")
for i, nf in enumerate(sorted(novel_files)[:5]):
    print(f"      {i+1}. {nf}")

# Save
test_fixed.to_csv('data/test_fixed.csv', index=False)
print(f"\n✅ Saved data/test_fixed.csv ({len(test_fixed)} rows)")

# Fix train.csv
print("\n2. Processing train.csv...")
train_df = pd.read_csv('data/train.csv')

print(f"   Original columns: {train_df.columns.tolist()}")
print(f"   Original shape: {train_df.shape}")

train_fixed = pd.DataFrame({
    'story_id': train_df['book_name'],
    'backstory': train_df['content'],
    'label': train_df['label']
})

print(f"\n   New columns: {train_fixed.columns.tolist()}")
print(f"   Label distribution:")
print(train_fixed['label'].value_counts())

# Save
train_fixed.to_csv('data/train_fixed.csv', index=False)
print(f"\n✅ Saved data/train_fixed.csv ({len(train_fixed)} rows)")

print("\n" + "="*60)
print("VERIFICATION")
print("="*60)

# Verify story_ids match novels
test_story_ids = set(test_fixed['story_id'].unique())
train_story_ids = set(train_fixed['story_id'].unique())
novel_basenames = set([f.replace('.txt', '') for f in os.listdir('data/novels') if f.endswith('.txt')])

print(f"\nUnique story_ids in test: {len(test_story_ids)}")
print(f"Unique story_ids in train: {len(train_story_ids)}")
print(f"Novel files in data/novels: {len(novel_basenames)}")

# Check for mismatches
test_missing = test_story_ids - novel_basenames
if test_missing:
    print(f"\n⚠️  WARNING: These test story_ids don't have novel files:")
    for sid in list(test_missing)[:5]:
        print(f"   - {sid}")
        print(f"     Expected file: data/novels/{sid}.txt")

train_missing = train_story_ids - novel_basenames
if train_missing:
    print(f"\n⚠️  WARNING: These train story_ids don't have novel files:")
    for sid in list(train_missing)[:5]:
        print(f"   - {sid}")

if not test_missing and not train_missing:
    print(f"\n✅ All story_ids have corresponding novel files!")

print("\n" + "="*60)
print("NEXT STEPS")
print("="*60)
print("\n1. Review the fixed files:")
print("   head -5 data/test_fixed.csv")
print("   head -5 data/train_fixed.csv")
print("\n2. If they look good, replace originals:")
print("   mv data/test.csv data/test_original.csv")
print("   mv data/test_fixed.csv data/test.csv")
print("   mv data/train.csv data/train_original.csv")
print("   mv data/train_fixed.csv data/train.csv")
print("\n3. Run main.py:")
print("   python3 main.py")
print("="*60)
