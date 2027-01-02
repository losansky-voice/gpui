//! Reads the system's font files ahead.
//!
//! The text system opens every installed font in turn before the first window can be made. Right
//! after the computer has started none of them is in memory, and with a thousand fonts waiting for
//! each takes longer than everything else a start does. Asking for all of them at once lets the
//! disk work on many together. Nothing depends on it: a folder missing here only costs the time.

use std::{
    fs::File,
    os::fd::AsRawFd,
    path::{Path, PathBuf},
    thread,
};

const THREADS: usize = 16;
/// Deep enough for every distribution's layout, and an end to links that lead in a circle.
const MAX_DEPTH: usize = 8;

/// Returns once everything has been asked for, not once it has arrived.
pub(crate) fn read_ahead() {
    let mut files = Vec::new();
    for folder in folders() {
        collect(&folder, MAX_DEPTH, &mut files);
    }
    let share = files.len().div_ceil(THREADS).max(1);
    thread::scope(|scope| {
        for files in files.chunks(share) {
            scope.spawn(|| files.iter().for_each(|file| ask_for(file)));
        }
    });
}

fn folders() -> Vec<PathBuf> {
    let mut folders = vec![
        PathBuf::from("/usr/share/fonts"),
        PathBuf::from("/usr/local/share/fonts"),
    ];
    if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
        folders.push(home.join(".fonts"));
        folders.push(home.join(".local/share/fonts"));
    }
    folders
}

fn collect(folder: &Path, depth: usize, files: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(folder) else {
        return;
    };
    for path in entries.flatten().map(|entry| entry.path()) {
        if is_font(&path) {
            files.push(path);
        } else if depth > 0 && path.is_dir() {
            collect(&path, depth - 1, files);
        }
    }
}

fn is_font(path: &Path) -> bool {
    path.extension().is_some_and(|extension| {
        ["ttf", "ttc", "otf", "otc"]
            .iter()
            .any(|font| extension.eq_ignore_ascii_case(font))
    })
}

fn ask_for(path: &Path) {
    if let Ok(file) = File::open(path) {
        // SAFETY: the descriptor is open for the whole call, which takes no memory of ours.
        unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_WILLNEED) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fonts_are_found_in_nested_folders_and_links_in_a_circle_end() {
        let root = std::env::temp_dir().join(format!("gpui-fonts-{}", std::process::id()));
        let nested = root.join("noto/cjk");
        std::fs::create_dir_all(&nested).unwrap();
        std::fs::write(root.join("a.ttf"), "").unwrap();
        std::fs::write(nested.join("b.TTC"), "").unwrap();
        std::fs::write(nested.join("fonts.dir"), "").unwrap();
        std::os::unix::fs::symlink(&root, nested.join("again")).unwrap();

        let mut files = Vec::new();
        collect(&root, 2, &mut files);
        files.iter().for_each(|file| ask_for(file));
        ask_for(&root.join("gone.ttf"));
        std::fs::remove_dir_all(&root).unwrap();

        files.sort();
        assert_eq!(files, [root.join("a.ttf"), nested.join("b.TTC")]);
    }
}
