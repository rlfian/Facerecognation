// Global variables
let dailyChart = null
let topUsersChart = null

// Initialize on page load
document.addEventListener("DOMContentLoaded", () => {
  loadDashboardStats()
  setupNavigation()
  loadUsers()
  loadAttendance()
})

function setupNavigation() {
  const navItems = document.querySelectorAll(".nav-item[data-section]")

  navItems.forEach((item) => {
    item.addEventListener("click", function (e) {
      e.preventDefault()

      const section = this.getAttribute("data-section")

      // Update active nav item
      navItems.forEach((nav) => nav.classList.remove("active"))
      this.classList.add("active")

      // Show corresponding section
      document.querySelectorAll(".section").forEach((sec) => {
        sec.classList.remove("active")
      })

      document.getElementById(`${section}Section`).classList.add("active")

      // Load data for the section
      if (section === "users") {
        loadUsers()
      } else if (section === "attendance") {
        loadAttendance()
      }
    })
  })
}

async function loadDashboardStats() {
  try {
    const response = await fetch("/api/admin/stats")
    const data = await response.json()

    if (data.success) {
      const stats = data.stats

      // Update stat cards
      document.getElementById("totalUsers").textContent = stats.total_users
      document.getElementById("todayAttendance").textContent = stats.today_attendance
      document.getElementById("pendingCount").textContent = stats.pending_registrations

      // Create charts
      createDailyChart(stats.daily_attendance)
      createTopUsersChart(stats.top_users)
    }
  } catch (error) {
    console.error("Error loading stats:", error)
  }
}

function createDailyChart(data) {
  const ctx = document.getElementById("dailyChart")

  if (dailyChart) {
    dailyChart.destroy()
  }

  const labels = data.map((d) => d.date)
  const values = data.map((d) => d.count)

  dailyChart = new Chart(ctx, {
    type: "line",
    data: {
      labels: labels,
      datasets: [
        {
          label: "Jumlah Absensi",
          data: values,
          borderColor: "#3b82f6",
          backgroundColor: "rgba(59, 130, 246, 0.1)",
          borderWidth: 2,
          fill: true,
          tension: 0.4,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: {
          display: false,
        },
      },
      scales: {
        y: {
          beginAtZero: true,
          ticks: {
            stepSize: 1,
          },
        },
      },
    },
  })
}

function createTopUsersChart(data) {
  const ctx = document.getElementById("topUsersChart")

  if (topUsersChart) {
    topUsersChart.destroy()
  }

  const labels = data.map((d) => d.name)
  const values = data.map((d) => d.count)

  topUsersChart = new Chart(ctx, {
    type: "bar",
    data: {
      labels: labels,
      datasets: [
        {
          label: "Jumlah Kehadiran",
          data: values,
          backgroundColor: "#10b981",
          borderColor: "#059669",
          borderWidth: 1,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      indexAxis: "y",
      plugins: {
        legend: {
          display: false,
        },
      },
      scales: {
        x: {
          beginAtZero: true,
          ticks: {
            stepSize: 1,
          },
        },
      },
    },
  })
}

async function loadUsers(search = "") {
  try {
    const url = search ? `/api/admin/users?search=${encodeURIComponent(search)}` : "/api/admin/users"
    const response = await fetch(url)
    const data = await response.json()

    if (data.success) {
      const tbody = document.getElementById("usersTableBody")

      if (data.users.length === 0) {
        tbody.innerHTML = '<tr><td colspan="5">Tidak ada data</td></tr>'
        return
      }

      tbody.innerHTML = data.users
  .map(
    (user) => `
          <tr>
              <td>${user.id}</td>
              <td>${user.nim}</td>
              <td>${user.fullname}</td>
              <td>${user.registered_at}</td>
              <td>
                  <a href="/user_detail/${user.id}" class="btn btn-sm btn-view">Detail</a>
                  <button class="btn btn-sm btn-delete" onclick="deleteUser(${user.id})">Hapus</button>
              </td>
          </tr>
      `
  )
  .join("")

    }
  } catch (error) {
    console.error("Error loading users:", error)
  }
}

function deleteUser(id) {
  if (!confirm("Yakin ingin menghapus user ini beserta seluruh data absensinya?")) return;

  fetch(`/api/admin/delete_user/${id}`, {
      method: "DELETE"
  })
  .then(res => res.json())
  .then(data => {
      alert(data.message);
      loadUsers(); // refresh tabel
  })
  .catch(err => {
      console.error("Error delete user:", err);
  });
}


async function loadAttendance(dateFrom = "", dateTo = "", search = "") {
  try {
    let url = "/api/admin/attendance?"
    if (dateFrom) url += `date_from=${dateFrom}&`
    if (dateTo) url += `date_to=${dateTo}&`
    if (search) url += `search=${encodeURIComponent(search)}&`

    const response = await fetch(url)
    const data = await response.json()

    if (data.success) {
      const tbody = document.getElementById("attendanceTableBody")

      if (data.attendance.length === 0) {
        tbody.innerHTML = '<tr><td colspan="5">Tidak ada data</td></tr>'
        return
      }

      tbody.innerHTML = data.attendance
        .map(
          (att) => `
                <tr>
                    <td>${att.id}</td>
                    <td>${att.nim}</td>
                    <td>${att.fullname}</td>
                    <td>${att.timestamp}</td>
                    <td><span class="badge badge-success">${att.confidence}%</span></td>
                </tr>
            `,
        )
        .join("")
    }
  } catch (error) {
    console.error("Error loading attendance:", error)
  }
}

function searchUsers() {
  const search = document.getElementById("userSearch").value
  loadUsers(search)
}

function searchAttendance() {
  const dateFrom = document.getElementById("dateFrom").value
  const dateTo = document.getElementById("dateTo").value
  const search = document.getElementById("attendanceSearch").value
  loadAttendance(dateFrom, dateTo, search)
}

async function downloadCSV() {
  try {
    const dateFrom = document.getElementById("dateFrom").value
    const dateTo = document.getElementById("dateTo").value
    const search = document.getElementById("attendanceSearch").value

    let url = "/api/admin/attendance?"
    if (dateFrom) url += `date_from=${dateFrom}&`
    if (dateTo) url += `date_to=${dateTo}&`
    if (search) url += `search=${encodeURIComponent(search)}&`

    const response = await fetch(url)
    const data = await response.json()

    if (data.success) {
      // Create CSV content
      let csv = "ID,NIM,Nama,Waktu,Confidence\n"
      data.attendance.forEach((att) => {
        csv += `${att.id},${att.nim},${att.fullname},${att.timestamp},${att.confidence}%\n`
      })

      // Download
      const blob = new Blob([csv], { type: "text/csv" })
      const url = window.URL.createObjectURL(blob)
      const a = document.createElement("a")
      a.href = url
      a.download = `attendance_${new Date().toISOString().split("T")[0]}.csv`
      document.body.appendChild(a)
      a.click()
      document.body.removeChild(a)
      window.URL.revokeObjectURL(url)
    }
  } catch (error) {
    console.error("Error downloading CSV:", error)
  }
}
