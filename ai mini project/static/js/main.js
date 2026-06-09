// Client-side Javascript logic for AI Placement System

document.addEventListener("DOMContentLoaded", () => {
    // Initialize Theme
    initTheme();

    // Setup file inputs if they exist
    initFileUploads();
});

/**
 * Handles Dark/Light Mode toggle and persistence
 */
function initTheme() {
    const themeToggleBtn = document.getElementById("theme-toggle");
    if (!themeToggleBtn) return;

    // Check saved preference or default to system
    const savedTheme = localStorage.getItem("theme");
    const systemPrefersDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
    
    if (savedTheme) {
        document.documentElement.setAttribute("data-theme", savedTheme);
        updateToggleIcon(savedTheme);
    } else if (systemPrefersDark) {
        document.documentElement.setAttribute("data-theme", "dark");
        updateToggleIcon("dark");
    } else {
        document.documentElement.setAttribute("data-theme", "light");
        updateToggleIcon("light");
    }

    themeToggleBtn.addEventListener("click", () => {
        const currentTheme = document.documentElement.getAttribute("data-theme");
        const newTheme = currentTheme === "dark" ? "light" : "dark";
        
        document.documentElement.setAttribute("data-theme", newTheme);
        localStorage.setItem("theme", newTheme);
        updateToggleIcon(newTheme);
        
        // Dispatch custom event for charts to redraw if necessary
        window.dispatchEvent(new Event('themeChanged'));
    });
}

function updateToggleIcon(theme) {
    const icon = document.querySelector("#theme-toggle i");
    if (!icon) return;
    if (theme === "dark") {
        icon.className = "fas fa-sun";
    } else {
        icon.className = "fas fa-moon";
    }
}

/**
 * Handles drag and drop and extension/size validation for resume upload
 */
function initFileUploads() {
    const uploadZone = document.getElementById("upload-zone");
    const fileInput = document.getElementById("resume-file");
    
    if (!uploadZone || !fileInput) return;
    
    // Drag & Drop event listeners
    ['dragenter', 'dragover'].forEach(eventName => {
        uploadZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            uploadZone.classList.add('bg-opacity-50', 'border-primary');
        }, false);
    });
    
    ['dragleave', 'drop'].forEach(eventName => {
        uploadZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            uploadZone.classList.remove('bg-opacity-50', 'border-primary');
        }, false);
    });
    
    uploadZone.addEventListener('drop', (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files.length) {
            fileInput.files = files;
            validateAndDisplayFile(files[0]);
        }
    });
    
    uploadZone.addEventListener('click', () => {
        fileInput.click();
    });
    
    fileInput.addEventListener('change', (e) => {
        if (fileInput.files.length) {
            validateAndDisplayFile(fileInput.files[0]);
        }
    });
}

function validateAndDisplayFile(file) {
    const fileInfoDiv = document.getElementById("file-info-display");
    const submitBtn = document.getElementById("analyze-btn");
    if (!fileInfoDiv) return;
    
    const maxSizeBytes = 5 * 1024 * 1024; // 5MB limit
    const allowedExtensions = ['pdf', 'docx', 'doc'];
    const extension = file.name.split('.').pop().toLowerCase();
    
    let errorMsg = "";
    
    if (!allowedExtensions.includes(extension)) {
        errorMsg = "Unsupported file type. Only PDF and DOCX documents are accepted.";
    } else if (file.size > maxSizeBytes) {
        errorMsg = "File is too large. Maximum size is 5MB.";
    }
    
    if (errorMsg) {
        fileInfoDiv.innerHTML = `
            <div class="alert alert-danger mb-0 mt-3 d-flex align-items-center">
                <i class="fas fa-exclamation-circle me-2"></i>
                <div>${errorMsg}</div>
            </div>
        `;
        if (submitBtn) submitBtn.disabled = true;
    } else {
        const sizeKb = (file.size / 1024).toFixed(1);
        fileInfoDiv.innerHTML = `
            <div class="card bg-success bg-opacity-10 border-success mt-3 p-3">
                <div class="d-flex align-items-center justify-content-between">
                    <div class="d-flex align-items-center">
                        <i class="fas fa-file-alt text-success fs-3 me-3"></i>
                        <div class="text-start">
                            <h6 class="mb-0 text-success text-truncate" style="max-width: 280px;">${file.name}</h6>
                            <small class="text-muted">${sizeKb} KB</small>
                        </div>
                    </div>
                    <span class="badge bg-success">Ready</span>
                </div>
            </div>
        `;
        if (submitBtn) submitBtn.disabled = false;
    }
}
