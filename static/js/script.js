document.addEventListener('DOMContentLoaded', () => {
    // Tab Switching
    const tabBtns = document.querySelectorAll('.tab-btn');
    const tabContents = document.querySelectorAll('.tab-content');

    tabBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            // Remove active class
            tabBtns.forEach(b => b.classList.remove('active'));
            tabContents.forEach(c => c.classList.remove('active'));
            
            // Add active class to clicked
            btn.classList.add('active');
            const tabId = btn.getAttribute('data-tab') + '-tab';
            document.getElementById(tabId).classList.add('active');
        });
    });

    // Drawing Canvas Logic
    const canvas = document.getElementById('drawing-pad');
    const ctx = canvas.getContext('2d');
    let isDrawing = false;
    
    // Initialize canvas with black background (to match MNIST)
    ctx.fillStyle = "black";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    
    // Set up drawing style (white brush)
    ctx.strokeStyle = "white";
    ctx.lineWidth = 15;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    const startPosition = (e) => {
        isDrawing = true;
        draw(e);
    };

    const endPosition = () => {
        isDrawing = false;
        ctx.beginPath();
    };

    const draw = (e) => {
        if (!isDrawing) return;
        
        e.preventDefault();
        
        let x, y;
        const rect = canvas.getBoundingClientRect();
        
        if (e.type.includes('mouse')) {
            x = e.clientX - rect.left;
            y = e.clientY - rect.top;
        } else if (e.type.includes('touch')) {
            x = e.touches[0].clientX - rect.left;
            y = e.touches[0].clientY - rect.top;
        }
        
        ctx.lineTo(x, y);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(x, y);
    };

    // Mouse events
    canvas.addEventListener('mousedown', startPosition);
    canvas.addEventListener('mouseup', endPosition);
    canvas.addEventListener('mousemove', draw);
    canvas.addEventListener('mouseleave', endPosition);
    
    // Touch events
    canvas.addEventListener('touchstart', startPosition, { passive: false });
    canvas.addEventListener('touchend', endPosition);
    canvas.addEventListener('touchmove', draw, { passive: false });

    // Clear Canvas
    document.getElementById('clear-btn').addEventListener('click', () => {
        ctx.fillStyle = "black";
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        
        // Hide results if showing
        hideResults();
    });

    // Upload Logic
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const imagePreview = document.getElementById('image-preview');
    const uploadPrompt = document.getElementById('upload-prompt');
    const predictUploadBtn = document.getElementById('predict-upload-btn');
    
    let currentUploadedBase64 = null;

    dropZone.addEventListener('click', () => fileInput.click());

    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('drag-active');
    });

    dropZone.addEventListener('dragleave', () => {
        dropZone.classList.remove('drag-active');
    });

    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('drag-active');
        if (e.dataTransfer.files.length) {
            handleFile(e.dataTransfer.files[0]);
        }
    });

    fileInput.addEventListener('change', () => {
        if (fileInput.files.length) {
            handleFile(fileInput.files[0]);
        }
    });

    function handleFile(file) {
        if (!file.type.startsWith('image/')) {
            showError('Please upload an image file.');
            return;
        }

        const reader = new FileReader();
        reader.onload = (e) => {
            currentUploadedBase64 = e.target.result;
            imagePreview.src = currentUploadedBase64;
            imagePreview.style.display = 'block';
            uploadPrompt.style.display = 'none';
            predictUploadBtn.disabled = false;
            
            // Hide previous results
            hideResults();
        };
        reader.readAsDataURL(file);
    }

    // Prediction Logic
    const predictDrawBtn = document.getElementById('predict-draw-btn');
    
    predictDrawBtn.addEventListener('click', () => {
        const base64Canvas = canvas.toDataURL('image/png');
        sendPrediction(base64Canvas);
    });
    
    predictUploadBtn.addEventListener('click', () => {
        if (currentUploadedBase64) {
            sendPrediction(currentUploadedBase64);
        }
    });
    
    // Reset Button
    document.getElementById('reset-btn').addEventListener('click', hideResults);

    function hideResults() {
        document.getElementById('result').style.display = 'none';
        document.getElementById('error').style.display = 'none';
        
        // Show tabs again
        const activeTab = document.querySelector('.tab-btn.active').getAttribute('data-tab');
        document.getElementById(activeTab + '-tab').style.display = 'block';
    }

    async function sendPrediction(base64Image) {
        // UI State: Loading
        const tabsBtns = document.querySelector('.tabs');
        const activeTabContent = document.querySelector('.tab-content.active');
        
        tabsBtns.style.pointerEvents = 'none';
        tabsBtns.style.opacity = '0.5';
        activeTabContent.style.display = 'none';
        
        document.getElementById('result').style.display = 'none';
        document.getElementById('error').style.display = 'none';
        document.getElementById('loading').style.display = 'block';

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({ image: base64Image })
            });

            const data = await response.json();

            document.getElementById('loading').style.display = 'none';
            tabsBtns.style.pointerEvents = 'auto';
            tabsBtns.style.opacity = '1';

            if (response.ok) {
                document.getElementById('prediction-text').innerText = data.prediction;
                document.getElementById('result').style.display = 'block';
            } else {
                showError(data.error || 'Failed to predict.');
                activeTabContent.style.display = 'block';
            }
        } catch (error) {
            console.error('Error:', error);
            document.getElementById('loading').style.display = 'none';
            tabsBtns.style.pointerEvents = 'auto';
            tabsBtns.style.opacity = '1';
            
            showError('Network error. Is the server running?');
            activeTabContent.style.display = 'block';
        }
    }
    
    function showError(msg) {
        document.getElementById('error-text').innerText = msg;
        document.getElementById('error').style.display = 'block';
        setTimeout(() => {
            document.getElementById('error').style.display = 'none';
        }, 3000);
    }
});
